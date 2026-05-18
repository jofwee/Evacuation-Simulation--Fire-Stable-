import torch
import torch.nn.functional as F
import random
import numpy as np
import os
import json
import multiprocessing
torch.set_num_threads(multiprocessing.cpu_count())
from game import FireExitAI, Point, BLOCK_SIZE, FIRE_DEATH_THRESHOLD, SMOKE_DEATH_THRESHOLD
from model import DuelingQNet, QTrainer

MAX_MEMORY = 500_000
BATCH_SIZE = 256
LR = 0.001
GAMMA = 0.97
EPSILON_START = 1.0
EPSILON_MIN = 0.02
EPSILON_DECAY = 0.99995
TRAIN_UPDATES_PER_STEP = 4

# ---------- SumTree & Prioritized Buffer ----------
class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(left + 1, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, p, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)
        self.write = (self.write + 1) % self.capacity
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx, p):
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        dataIdx = idx - self.capacity + 1
        return (idx, self.tree[idx], self.data[dataIdx])

class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_increment=0.001):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = 1e-6

    def _get_priority(self, error):
        return (np.abs(error) + self.epsilon) ** self.alpha

    def add(self, error, sample):
        p = self._get_priority(error)
        self.tree.add(p, sample)

    def sample(self, n):
        batch = []
        idxs = []
        segment = self.tree.total() / n
        priorities = []
        self.beta = np.min([1., self.beta + self.beta_increment])
        for i in range(n):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            (idx, p, data) = self.tree.get(s)
            priorities.append(p)
            batch.append(data)
            idxs.append(idx)
        sampling_probabilities = priorities / self.tree.total()
        is_weight = np.power(self.tree.n_entries * sampling_probabilities, -self.beta)
        is_weight /= is_weight.max()
        return batch, idxs, is_weight

    def update(self, idx, error):
        p = self._get_priority(error)
        self.tree.update(idx, p)


class Agent:
    def __init__(self):
        self.TRAIN_UPDATES_PER_STEP = 4
        self.n_games = 0
        self.epsilon = EPSILON_START
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY
        self.gamma = GAMMA

        # Model – now vec_size=63 (added 5 second‑door features)
        self.model = DuelingQNet(grid_channels=1, grid_size=7, vec_size=63, hidden_size=64, output_size=4)
        self.target_model = DuelingQNet(grid_channels=1, grid_size=7, vec_size=63, hidden_size=64, output_size=4)
        self.target_model.load_state_dict(self.model.state_dict())
        self.trainer = QTrainer(self.model, lr=LR, gamma=GAMMA, target_model=self.target_model)

        self.memory = PrioritizedReplayBuffer(MAX_MEMORY)
        self.default_priority = 2.0
        self.train_steps = 0
        self.target_update_freq = 500

    def get_state(self, game, person_index):
        head = game.persons[person_index]
        active_persons = {
            game.persons[j]
            for j in range(len(game.persons))
            if j != person_index and not game.escaped[j] and not game.dead[j]
        }
        nearest_exit = game.get_nearest_exit(head)
        safest_exit  = game.get_safest_exit(head)
        safest_hazard, safest_dist = game._score_exit(head, safest_exit)
        max_path = (game.w + game.h) / BLOCK_SIZE
        norm_hazard = 1.0 if safest_dist == float('inf') else min(safest_hazard, max_path) / max(max_path, 1)

        def wall_at(dr, dc, dist):
            pt = Point(head.x + dc * BLOCK_SIZE * dist, head.y + dr * BLOCK_SIZE * dist)
            return game._is_wall_or_boundary(pt)

        def fire_at(dr, dc, dist):
            pt = Point(head.x + dc * BLOCK_SIZE * dist, head.y + dr * BLOCK_SIZE * dist)
            return pt in game.fire_cells

        danger_features = []
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            for dist in [1,3,5,7]:
                danger_features.append(float(wall_at(dr, dc, dist)))
                danger_features.append(float(fire_at(dr, dc, dist)))

        local_grid = []
        fire_in_grid = False
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                pt = Point(head.x + dc * BLOCK_SIZE, head.y + dr * BLOCK_SIZE)
                if pt in game.fire_cells:
                    local_grid.append(2.0)
                    fire_in_grid = True
                elif pt in game.smoke_cells:
                    local_grid.append(game.smoke_cells[pt] / 3.0)
                elif pt in game.exits:
                    local_grid.append(-1.0)
                elif game._is_wall_or_boundary(pt):
                    local_grid.append(1.0)
                elif pt in active_persons:
                    local_grid.append(0.5)
                else:
                    local_grid.append(0.0)

        last_action = game.last_actions[person_index]
        raw_dist = game._exit_distances.get(safest_exit, {}).get(head, float('inf'))
        max_possible = (game.w + game.h) / BLOCK_SIZE
        norm_dist = 1.0 if raw_dist == float('inf') else min(raw_dist, max_possible) / max_possible
        norm_exposure = min(game.fire_exposure[person_index] / FIRE_DEATH_THRESHOLD, 1.0)
        norm_smoke_exposure = min(game.smoke_exposure[person_index] / SMOKE_DEATH_THRESHOLD, 1.0)
        current_smoke_layer = game.smoke_cells.get(head, 0) / 3.0

        in_room_flag = 1.0 if game.in_room(head) else 0.0
        door1, door1_dist, door2, door2_dist = game.get_nearest_unblocked_door(head)

        # Door 1 features
        if door1 is not None:
            d1_left  = float(door1.x < head.x)
            d1_right = float(door1.x > head.x)
            d1_up    = float(door1.y < head.y)
            d1_down  = float(door1.y > head.y)
            max_room = (game.w + game.h) / BLOCK_SIZE
            norm_d1_dist = min(door1_dist, max_room) / max_room
        else:
            d1_left = d1_right = d1_up = d1_down = 0.0
            norm_d1_dist = 1.0

        # Door 2 features
        if door2 is not None:
            d2_left  = float(door2.x < head.x)
            d2_right = float(door2.x > head.x)
            d2_up    = float(door2.y < head.y)
            d2_down  = float(door2.y > head.y)
            norm_d2_dist = min(door2_dist, max_room) / max_room
        else:
            d2_left = d2_right = d2_up = d2_down = 0.0
            norm_d2_dist = 1.0

        state = danger_features + [
            nearest_exit.x < head.x, nearest_exit.x > head.x,
            nearest_exit.y < head.y, nearest_exit.y > head.y,
            safest_exit.x < head.x, safest_exit.x > head.x,
            safest_exit.y < head.y, safest_exit.y > head.y,
            head.x / game.w, head.y / game.h,
            last_action[0], last_action[1], last_action[2], last_action[3],
            norm_dist, float(fire_in_grid), norm_exposure, norm_hazard,
            in_room_flag,
            d1_left, d1_right, d1_up, d1_down, norm_d1_dist,
            d2_left, d2_right, d2_up, d2_down, norm_d2_dist,
            norm_smoke_exposure, current_smoke_layer,
        ] + local_grid

        assert len(state) == 112, f"State size mismatch: {len(state)}"
        grid_flat = state[-49:]   # last 49 are local_grid
        grid_2d = np.array(grid_flat).reshape(7, 7).astype(np.float32)
        grid_2d = np.expand_dims(grid_2d, axis=0)
        vec = np.array(state[:-49], dtype=np.float32)   # first 61 features
        return grid_2d, vec

    def remember(self, sg, sv, action, reward, nsg, nsv, done, n_steps=1):
        # store n-step count along with the transition
        self.memory.add(self.default_priority, (sg, sv, action, reward, nsg, nsv, done, n_steps))

    def train_step(self):
        if self.memory.tree.n_entries < BATCH_SIZE:
            return
        batch, idxs, is_weights = self.memory.sample(BATCH_SIZE)
        sg, sv, a, r, nsg, nsv, d, steps = zip(*batch)

        sg = torch.tensor(np.array(sg))
        sv = torch.tensor(np.array(sv))
        nsg = torch.tensor(np.array(nsg))
        nsv = torch.tensor(np.array(nsv))
        a = torch.tensor([np.argmax(act) for act in a], dtype=torch.long).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float)
        d = torch.tensor(d, dtype=torch.bool)
        steps_t = torch.tensor(steps, dtype=torch.float)

        q_pred = self.model(sg, sv)
        q_vals = q_pred.gather(1, a).squeeze()

        with torch.no_grad():
            online_q_next = self.model(nsg, nsv)
            best_a = torch.argmax(online_q_next, dim=1)
            target_q_next = self.target_model(nsg, nsv)
            next_q_vals = target_q_next.gather(1, best_a.unsqueeze(1)).squeeze()
            # apply multi-step discount per sample
            discount = torch.pow(self.gamma, steps_t)
            targets = r + (1 - d.float()) * discount * next_q_vals

        is_weights_t = torch.tensor(is_weights, dtype=torch.float)
        loss = (is_weights_t * F.smooth_l1_loss(q_vals, targets, reduction='none')).mean()

        self.trainer.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.trainer.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        td_errors = (targets - q_vals).detach().abs().cpu().numpy()
        for idx, err in zip(idxs, td_errors):
            self.memory.update(idx, err)

    def train_short_memory(self, sg, sv, action, reward, nsg, nsv, done, n_steps=1):
        self.remember(sg, sv, action, reward, nsg, nsv, done, n_steps)

    def train_long_memory(self):
        for _ in range(10):
            self.train_step()

    def get_action(self, sg, sv):
        # NOTE: epsilon decay is handled externally to avoid decaying per internal substep
        if random.random() < self.epsilon:
            move = random.randint(0, 3)
            final_move = [0,0,0,0]
            final_move[move] = 1
        else:
            sg_t = torch.tensor(sg).unsqueeze(0)
            sv_t = torch.tensor(sv).unsqueeze(0)
            with torch.no_grad():
                q = self.model(sg_t, sv_t)
            move = torch.argmax(q).item()
            final_move = [0,0,0,0]
            final_move[move] = 1
        return final_move

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train():
    record = 0
    best_avg = 0
    plot_scores = []
    agent = Agent()
    game = FireExitAI()
    # Disable rendering and frame rate limiting for faster headless training
    # This keeps the environment logic but skips drawing and clock.wait.
    # Some pygame builds make `clock.tick` a read-only attribute, so
    # replace the clock with a small no-op wrapper instead of assigning
    # to `game.clock.tick` directly.
    game._update_ui = lambda: None
    try:
        game.clock.tick = lambda *a, **k: None
    except Exception:
        class NoopClock:
            def tick(self, *a, **k):
                return 0
        game.clock = NoopClock()

    while True:
        states_grid = []
        states_vec = []

        for i in range(len(game.persons)):
            if game.escaped[i] or game.dead[i]:
                states_grid.append(None)
                states_vec.append(None)
                continue
            sg, sv = agent.get_state(game, i)
            states_grid.append(sg)
            states_vec.append(sv)

        # Create an actions callable so the environment will request fresh actions each internal substep
        last_actions_holder = []
        def actions_callable():
            acts = []
            for j in range(len(game.persons)):
                if game.escaped[j] or game.dead[j]:
                    acts.append([0,0,0,0])
                    continue
                sg, sv = agent.get_state(game, j)
                act = agent.get_action(sg, sv)
                acts.append(act)
            # store last actions for use after play_step returns
            last_actions_holder.clear()
            last_actions_holder.extend(acts)
            return acts

        rewards, done, score = game.play_step(actions_callable)
        # determine how many internal simulation substeps were executed
        steps_used = max(1, int(game.time_scale))

        for i in range(len(game.persons)):
            if states_grid[i] is None:
                continue
            if game.escaped[i] or game.dead[i]:
                nsg = states_grid[i]
                nsv = states_vec[i]
            else:
                nsg, nsv = agent.get_state(game, i)
            agent_done = game.escaped[i] or game.dead[i]
            # store transition (state before multi-step, reward aggregated, next state after)
            action_to_store = last_actions_holder[i] if last_actions_holder else [0,0,0,0]
            agent.train_short_memory(states_grid[i], states_vec[i], action_to_store,
                                     rewards[i], nsg, nsv, agent_done, n_steps=steps_used)

        # perform multiple training updates per environment step
        for _ in range(TRAIN_UPDATES_PER_STEP):
            agent.train_step()

        # decay epsilon once per environment step (not per action)
        agent.decay_epsilon()

        if done:
            escaped_count = sum(game.escaped)
            fire_size = len(game.fire_cells)
            total = len(game.persons)

            game.reset()
            agent.n_games += 1
            
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()

            plot_scores.append(score)
            recent_avg = np.mean(plot_scores[-50:]) if len(plot_scores) >= 50 else 0
            if recent_avg > best_avg:
                best_avg = recent_avg
                agent.model.save('model_consistent.pth')
                # persist meta alongside model so resumed training can pick up epsilon
                try:
                    os.makedirs('./model', exist_ok=True)
                    with open('./model/checkpoint_meta.json', 'w') as mf:
                        json.dump({'epsilon': agent.epsilon, 'n_games': agent.n_games}, mf)
                except Exception:
                    pass

            print(f'Round {agent.n_games} | Escaped {escaped_count}/{total} | '
                  f'Avg50 {round(recent_avg, 2)} | '
                  f'Fire cells {fire_size}')


if __name__ == '__main__':
    train()