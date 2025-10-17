import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import os

class QNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class DeepQLearningAI:
    def __init__(self, state_size, action_size=218, hidden_size=128, lr=0.001, gamma=0.95):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.model = QNetwork(state_size, hidden_size, action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.memory = []
        self.batch_size = 64
        model_path = os.path.join(os.path.dirname(__file__), "dql_chess_model.pth")
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
            self.model.eval()
            print(f" Loaded pre-trained DQL model from {model_path}")
        except FileNotFoundError:
            pass  
        except Exception as e:
            print(f"Error loading model: {e}")
    def remember(self, state, action_idx, reward, next_state, done):
        self.memory.append((state, action_idx, reward, next_state, done))
        if len(self.memory) > 50000:
            self.memory.pop(0)

    def act(self, state, valid_moves, epsilon=0.1):
        if random.random() < epsilon:
            return random.choice(valid_moves)
        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.model(state_tensor).detach().numpy()[0]
            valid_q_values = q_values[:len(valid_moves)]
            best_action_index = np.argmax(valid_q_values)
            return valid_moves[best_action_index]
    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)

        for state, action_idx, reward, next_state, done in batch:
            state_tensor = torch.FloatTensor(state)
            next_state_tensor = torch.FloatTensor(next_state)
            q_values = self.model(state_tensor)
            with torch.no_grad():
                next_q_values = self.model(next_state_tensor)

            target = q_values.clone()
            if action_idx >= self.action_size:
                continue

            if done:
                target[action_idx] = reward
            else:
                target[action_idx] = reward + self.gamma * torch.max(next_q_values)

            loss = self.criterion(q_values, target)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

def encode_board(board):
    mapping = {
        "--": 0,
        "wp": 1, "bp": -1,
        "wR": 2, "bR": -2,
        "wN": 3, "bN": -3,
        "wB": 4, "bB": -4,
        "wQ": 5, "bQ": -5,
        "wK": 6, "bK": -6
    }
    flat_board = [mapping[p] for row in board for p in row]
    return np.array(flat_board, dtype=np.float32)

def findBestMove(game_state, valid_moves, return_queue):
    ai = DeepQLearningAI(state_size=64, action_size=218)
    state = encode_board(game_state.board)
    move = ai.act(state, valid_moves)
    return_queue.put(move)
