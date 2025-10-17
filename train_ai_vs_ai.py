import torch
import ChessEngine
import ChessAI
import ChessAI_DQL
import numpy as np
from multiprocessing import Pool, cpu_count
import random
import time
import os

MAX_EPISODES = 400       
BATCH_SIZE = 8            
TRAIN_INTERVAL = 2        
PRINT_INTERVAL = 1        
SAVE_MODEL_PATH = "dql_chess_model.pth"
DEPTH_TRAIN = 2       
EPSILON = 0.1             


ChessAI.DEPTH = DEPTH_TRAIN
os.environ["OMP_NUM_THREADS"] = "1"  

def play_one_game(_):
    dql_ai_local = ChessAI_DQL.DeepQLearningAI(state_size=64, action_size=218)
    game_state = ChessEngine.GameState()
    valid_moves = game_state.getValidMoves()
    move_count = 0
    total_reward = 0
    experiences = []  

    while not game_state.checkmate and not game_state.stalemate and move_count < 100:
        state = ChessAI_DQL.encode_board(game_state.board)
        if game_state.white_to_move:
            best_score = -ChessAI.CHECKMATE
            move = None
            for m in valid_moves:
                game_state.makeMove(m)
                score = -ChessAI.NegaMaxwithpruning(
                    game_state,
                    game_state.getValidMoves(),
                    ChessAI.DEPTH - 1,
                    -ChessAI.CHECKMATE,
                    ChessAI.CHECKMATE,
                    -1
                )
                game_state.undoMove()
                if score > best_score:
                    best_score = score
                    move = m
            if move is None:
                move = random.choice(valid_moves)
        else:
            move = dql_ai_local.act(state, valid_moves, epsilon=EPSILON)
        game_state.makeMove(move)
        move_count += 1
        next_state = ChessAI_DQL.encode_board(game_state.board)
        if game_state.checkmate:
            reward = 1 if not game_state.white_to_move else -1
            done = True
        elif game_state.stalemate:
            reward = 0.2
            done = True
        else:
            reward = 0.01
            done = False
        total_reward += reward
        if not game_state.white_to_move:
            try:
                action_idx = valid_moves.index(move)
                if action_idx < 218:  # tránh out-of-bounds
                    experiences.append((state, action_idx, reward, next_state, done))
            except ValueError:
                pass
        valid_moves = game_state.getValidMoves()

    return total_reward, move_count, experiences
def train_parallel():
    dql_ai = ChessAI_DQL.DeepQLearningAI(state_size=64, action_size=218)
    rewards = []

    with Pool(processes=min(BATCH_SIZE, cpu_count())) as pool:
        batch_count = MAX_EPISODES // BATCH_SIZE
        for batch in range(1, batch_count + 1):
            results = pool.map(play_one_game, range(BATCH_SIZE))
            batch_rewards = []
            for reward, moves, exps in results:
                rewards.append(reward)
                batch_rewards.append(reward)
                for e in exps:
                    dql_ai.remember(*e)

            avg_reward = np.mean(batch_rewards)
            if batch % TRAIN_INTERVAL == 0:
                dql_ai.replay()
            if batch % PRINT_INTERVAL == 0:
                print(f" Batch {batch}/{batch_count} | Avg Reward: {avg_reward:.3f} | Mem: {len(dql_ai.memory)}")
        torch.save(dql_ai.model.state_dict(), SAVE_MODEL_PATH)
        print(f"✅ Đã lưu mô hình tại: {SAVE_MODEL_PATH}")
if __name__ == "__main__":
    start_time = time.time()
    train_parallel()
    print(f"⏱️ Hoàn tất trong {time.time() - start_time:.2f} giây.")
