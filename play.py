import sys
import os
import json
import threading

_train_lock = threading.Lock()

# Set SDL_VIDEODRIVER BEFORE importing pygame if running in headless mode
if '--train' in sys.argv or '--headless' in sys.argv:
    os.environ['SDL_VIDEODRIVER'] = 'dummy'

import torch
import pygame
import game as game_module
from game import FireExitAI, Point, BLOCK_SIZE
from model import DuelingQNet
from agent import Agent
import signal
import numpy as np

DEBUG_STUCK = True
DEBUG_POS = False

def train_headless():
    """Headless training mode (no visualization, terminal output only)."""
    import sys as sys_module
    import time as time_module
    
    # Flush immediately for subprocess output capture
    sys_module.stdout.flush()
    
    print('\n' + '='*60, flush=True)
    print('HEADLESS TRAINING MODE', flush=True)
    print('='*60, flush=True)
    print('Training agents with no visualization.', flush=True)
    print('Press Ctrl+C to stop and save models.\n', flush=True)
    # Show initial agent epsilon immediately so user sees progress starting state
    agent = Agent()
    print(f'Initial epsilon: {agent.epsilon:.4f} | Progress prints every 100 steps', flush=True)

    game = FireExitAI()
    game.time_scale = 1.0  # Normal simulation speed

    # If a checkpoint exists, load model weights and epsilon metadata
    try:
        ckpt_path = './model/model_consistent.pth'
        meta_path = './model/checkpoint_meta.json'
        if os.path.exists(ckpt_path):
            agent.model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
            print('Loaded checkpoint weights from model_consistent.pth', flush=True)
        if os.path.exists(ckpt_path) and os.path.exists(meta_path):
            with open(meta_path, 'r') as mf:
                meta = json.load(mf)
            # restore epsilon if present, otherwise keep default
            if 'epsilon' in meta:
                agent.epsilon = float(meta.get('epsilon', agent.epsilon))
                print(f"Restored epsilon={agent.epsilon:.4f} from checkpoint metadata", flush=True)
    except Exception:
        pass
    
    # Disable UI rendering and clock limiting
    game._update_ui = lambda: None
    try:
        game.clock.tick = lambda *a, **k: None
    except Exception:
        class NoopClock:
            def tick(self, *a, **k):
                return 0
        game.clock = NoopClock()
    
    record = 0
    best_avg = 0
    plot_scores = meta.get('plot_scores', []) if 'meta' in dir() else []
    step_count = int(meta.get('step_count', 0)) if 'meta' in dir() else 0
    episode = int(meta.get('episode', 0)) if 'meta' in dir() else 0
    last_print_step = step_count
    
    def signal_handler(sig, frame):
        print(f'\n\n>> Ctrl+C detected. Saving models and exiting...', flush=True)
        try:
            agent.model.save()
            agent.model.save('model_consistent.pth')
            # also save epsilon and other small metadata
            os.makedirs('./model', exist_ok=True)
            with open('./model/checkpoint_meta.json', 'w') as mf:
                json.dump({'epsilon': agent.epsilon, 'n_games': agent.n_games, 'step_count': step_count, 'episode': episode, 'plot_scores': plot_scores}, mf)
            print(f'>> Models saved to ./model/', flush=True)
        except Exception as e:
            print(f'>> Error saving models: {e}', flush=True)
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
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
        last_actions_holder.clear()
        last_actions_holder.extend(acts)
        return acts
    
    try:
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

            rewards, done, score = game.play_step(actions_callable)
            steps_used = max(1, int(getattr(game, 'time_scale', 1.0)))
            step_count += 1

            for i in range(len(game.persons)):
                if states_grid[i] is None:
                    continue
                if game.escaped[i] or game.dead[i]:
                    nsg = states_grid[i]
                    nsv = states_vec[i]
                else:
                    nsg, nsv = agent.get_state(game, i)
                agent_done = game.escaped[i] or game.dead[i]
                action_to_store = last_actions_holder[i] if last_actions_holder else [0,0,0,0]
                agent.train_short_memory(states_grid[i], states_vec[i], action_to_store,
                                         rewards[i], nsg, nsv, agent_done, n_steps=steps_used)

            for _ in range(getattr(agent, 'TRAIN_UPDATES_PER_STEP', 2)):
                agent.train_step()
            agent.decay_epsilon()
            
            # Print progress every 100 steps to show training is running
            if step_count - last_print_step >= 100:
                last_print_step = step_count
                print(f'[PROGRESS] Steps: {step_count:6d} | Episodes: {episode:4d} | Epsilon: {agent.epsilon:.4f}', flush=True)

            if done:
                episode += 1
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
                recent_avg = np.mean(plot_scores[-50:]) if len(plot_scores) >= 1 else 0
                if recent_avg > best_avg:
                    best_avg = recent_avg
                    agent.model.save('model_consistent.pth')
                    # persist meta alongside model so resumed training can pick up epsilon
                    try:
                        os.makedirs('./model', exist_ok=True)
                        with open('./model/checkpoint_meta.json', 'w') as mf:
                            json.dump({'epsilon': agent.epsilon, 'n_games': agent.n_games, 'step_count': step_count, 'episode': episode, 'plot_scores': plot_scores}, mf)
                    except Exception:
                        pass

                print(f'Episode {episode:4d} | Escaped {escaped_count}/{total} | Score {score:6.1f} | '
                      f'Avg50 {recent_avg:6.2f} | Eps {agent.epsilon:.4f}', flush=True)
    
    except KeyboardInterrupt:
        print(f'\n\n>> Training interrupted. Saving models...', flush=True)
        try:
            agent.model.save()
            agent.model.save('model_consistent.pth')
            print(f'>> Models saved to ./model/', flush=True)
        except Exception as e:
            print(f'>> Error saving models: {e}', flush=True)

def play():
    agent = Agent()
    # Try to load a consistent checkpoint and its metadata into the existing agent
    try:
        ckpt_path = './model/model_consistent.pth'
        meta_path = './model/checkpoint_meta.json'
        if os.path.exists(ckpt_path):
            # load weights into the agent's model (don't replace the instance)
            agent.model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
            # sync target model and trainer to the loaded weights
            try:
                agent.target_model.load_state_dict(agent.model.state_dict())
            except Exception:
                pass
            try:
                # ensure trainer references the correct model objects
                if hasattr(agent, 'trainer'):
                    agent.trainer.model = agent.model
                    agent.trainer.target_model = agent.target_model
            except Exception:
                pass
            agent.model.eval()
            # restore epsilon if metadata exists, otherwise start greedy for observation
            agent.epsilon = 0.0
            print(f'Loaded checkpoint. Epsilon restored to {agent.epsilon:.4f}')
        else:
            agent.epsilon = 1.0
    except Exception:
        agent.epsilon = 1.0

    game = FireExitAI()
    # Controls added here:
    #   Space -> pause / unpause
    #   Up Arrow -> increase FPS
    #   Down Arrow -> decrease FPS
    fps = 30
    paused = False
    # when True, changing FPS only affects rendering (visual framerate)
    # and does NOT speed up the simulation logic. Toggle with 'v'.
    visual_only = True

    # prefer updating the module SPEED instead of assigning to clock.tick
    # (pygame Clock.tick is read-only on some builds)
    # update the module-level SPEED used inside `game.play_step`
    try:
        game.time_scale = 1.0 if visual_only else fps / 30.0
    except Exception:
        pass

    # Keep original UI rendering
    pass

    # Wrap the game's clock so we can enforce the chosen fps regardless
    # of internal calls to clock.tick(arg). The wrapper ignores the
    # passed argument and uses our `fps` value.
    class ClockWrapper:
        def __init__(self, inner, get_fps):
            self._inner = inner
            self._get_fps = get_fps
        def tick(self, *args, **kwargs):
            try:
                return self._inner.tick(self._get_fps())
            except Exception:
                return self._inner.tick(*args, **kwargs)
        def __getattr__(self, name):
            return getattr(self._inner, name)

    game.clock = ClockWrapper(game.clock, lambda: fps)

    # wrap play_step so when paused we still process events and redraw,
    # but we do not advance the simulation state
    original_play_step = game.play_step
    def play_step_wrapper(actions):
        nonlocal paused, fps, visual_only, training_active
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                if training_active:
                    print('Saving models before exit...')
                    try:
                        if _train_thread is not None:
                             _train_thread.join()
                        agent.model.save()
                        agent.model.save('model_consistent.pth')
                        os.makedirs('./model', exist_ok=True)
                        with open('./model/checkpoint_meta.json', 'w') as mf:
                           json.dump({'epsilon': agent.epsilon, 'n_games': agent.n_games, 'step_count': step_count, 'episode': episode, 'plot_scores': plot_scores}, mf)
                        print('Models saved.')
                    except Exception as e:
                        print(f'Error saving: {e}')
                pygame.quit()
                quit()
            
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); quit()
                if event.key == pygame.K_SPACE:
                    paused = not paused
                    print('Paused' if paused else 'Resumed')
                if event.key == pygame.K_v:
                    visual_only = not visual_only
                    try:
                        game.time_scale = 1.0 if visual_only else fps / 30.0
                    except Exception:
                        pass
                    print('Visual-only mode' if visual_only else 'Simulation-scaled mode')
                if event.key == pygame.K_t:
                    training_active = not training_active
                    print('Training ON' if training_active else 'Training OFF')
                if event.key == pygame.K_UP:
                    fps = min(240, fps + 5)
                    try:
                        game.time_scale = 1.0 if visual_only else fps / 30.0
                    except Exception:
                        pass
                    print(f'FPS set to {fps}')
                if event.key == pygame.K_DOWN:
                    fps = max(1, fps - 5)
                    try:
                        game.time_scale = 1.0 if visual_only else fps / 30.0
                    except Exception:
                        pass
                    print(f'FPS set to {fps}')

        if paused:
            # redraw UI and wait at the chosen FPS but don't advance env
            game._update_ui()
            game.clock.tick(fps)
            return [0.0] * len(game.persons), False, game.score
        else:
            return original_play_step(actions)

    game.play_step = play_step_wrapper
    print('Model loaded, watching agents...')

    step_count = 0
    episode = 0
    plot_scores = []
    last_positions = [None] * len(game.persons)
    stuck_counter = [0] * len(game.persons)

    # training state
    training_active = False
    record = 0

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
        last_actions_holder.clear()
        last_actions_holder.extend(acts)
        return acts
    
    _train_thread = None
    last_print_step = 0
    while True:
        # capture pre-step states for training
        states_grid = []
        states_vec = []
        for i in range(len(game.persons)):
            if game.escaped[i] or game.dead[i]:
                states_grid.append(None)
                states_vec.append(None)
            else:
                sg, sv = agent.get_state(game, i)
                states_grid.append(sg)
                states_vec.append(sv)

            if DEBUG_POS and i == 4:
                head = game.persons[i]
                direct_down = Point(head.x, head.y + BLOCK_SIZE)
                print(f'Agent {i} at {head} | bfs={game.bfs_distance(head)} | down1 wall={game._is_wall_or_boundary(direct_down)}')

            if DEBUG_STUCK:
                head = game.persons[i]
                if last_positions[i] != head:
                    stuck_counter[i] = 0
                else:
                    stuck_counter[i] += 1
                last_positions[i] = head

            # note: actions are provided by actions_callable so play_step
            # will request fresh actions each internal substep

        rewards, done, score = game.play_step(actions_callable)
        # determine n internal substeps approximated by time_scale
        steps_used = max(1, int(getattr(game, 'time_scale', 1.0)))

        step_count += 1
        if training_active and step_count - last_print_step >= 100:
            last_print_step = step_count
            print(f'[PROGRESS] Steps: {step_count:6d} | Episodes: {episode:4d} | Epsilon: {agent.epsilon:.4f}', flush=True)
        # training update
        if training_active:
            # snapshot data for background thread (avoid race conditions)
            snapshot = []
            for i in range(len(game.persons)):
                if states_grid[i] is None:
                    continue
                if game.escaped[i] or game.dead[i]:
                    nsg = states_grid[i]
                    nsv = states_vec[i]
                else: 
                    nsg, nsv = agent.get_state(game, i)
                agent_done = game.escaped[i] or game.dead[i]
                action_to_store = last_actions_holder[i] if last_actions_holder else [0,0,0,0]
                snapshot.append((states_grid[i], states_vec[i], action_to_store, rewards[i], nsg, nsv, agent_done, steps_used))
            
            def background_train(snap):
                with _train_lock:
                    for (sg, sv, act, rew, nsg, nsv, done, steps) in snap:
                        agent.train_short_memory(sg, sv, act, rew, nsg, nsv, done, n_steps=steps)
                    for _ in range(getattr(agent, 'TRAIN_UPDATES_PER_STEP', 2)):
                        agent.train_step()
                    agent.decay_epsilon()

            if _train_thread is None or not _train_thread.is_alive():
                _train_thread = threading.Thread(target=background_train, args=(snapshot,), daemon=True)
                _train_thread.start()

        if done:
            episode += 1
            escaped = sum(game.escaped)
            total = len(game.persons)
            print(f'Episode {episode} | Escaped: {escaped}/{total} | Score: {score}')
            if training_active:
                agent.n_games += 1
                if _train_thread is not None:
                    _train_thread.join()
                agent.train_long_memory()
                plot_scores.append(score)
                recent_avg = np.mean(plot_scores[-50:]) if len(plot_scores) >= 1 else 0
                if score > record:
                    record = score
                    agent.model.save()
                if recent_avg > 0:
                    agent.model.save('model_consistent.pth')
                    try:
                        os.makedirs('./model', exist_ok=True)
                        with open('./model/checkpoint_meta.json', 'w') as mf:
                            json.dump({'epsilon': agent.epsilon, 'n_games': agent.n_games, 'step_count': step_count, 'episode': episode, 'plot_scores': plot_scores}, mf)
                    except Exception:
                        pass

            game.reset()
            last_positions = [None] * len(game.persons)
            stuck_counter = [0] * len(game.persons)

if __name__ == '__main__':
    if '--train' in sys.argv or '--headless' in sys.argv:
        train_headless()
    else:
        play()