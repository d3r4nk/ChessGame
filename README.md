Overview

ChessGame is a Python-based chess application that supports both Singleplayer (Human vs AI) and Multiplayer (Human vs Human) modes. The project combines classical search-based AI using NegaMax with modern reinforcement learning (Deep Q-Learning) techniques, allowing one AI to train itself by playing against the NegaMax engine. The game is presented with a graphical interface (via pygame), enabling human interaction, move animation, visualization of chess rules, and checking end-game states like checkmate or stalemate.

This project is modular, extensible, and designed to be a foundation for further AI and gameplay extensions.

Features

Singleplayer mode: play against AI powered by NegaMax (a variant of Minimax)

Multiplayer/local mode: two humans can play on the same board

Deep Q-Learning (DQL) AI: the AI can self-train by playing repeatedly against the NegaMax engine

Training script: train_ai_vs_ai.py (or parallel version) automates self-play and model updates

Model persistence: ability to save and load trained models using .pth files

Graphical user interface (GUI): board rendering, piece movement, highlighting valid moves, animations

Game logic: supports full chess rules (legal moves, checks, checkmate, stalemate, undo, move history)

Parallel training: leveraging multiprocessing to train multiple games concurrently to speed up learning

Modular architecture: separate components for engine logic, AI, GUI, and training for easy extension

Technologies Used

Python 3.x – core language of the project

pygame – for game rendering, user input, animations

PyTorch – neural network framework used in Deep Q-Learning AI

Multiprocessing (Python standard library) – to support parallel self-play training

NegaMax algorithm – classical search algorithm used for baseline AI

File I/O / Serialization – saving/loading model weights (.pth)

Object-Oriented Design / Modular structure – engine, AI, GUI, training modules separated
