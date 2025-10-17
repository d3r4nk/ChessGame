#Dùng pygame để tạo giao diện đồ họa   
import pygame as p
import ChessEngine, ChessAI, ChessAI_DQL
import sys  
from multiprocessing import Process, Queue
import time

BOARD_WIDTH = BOARD_HEIGHT = 512
MOVE_LOG_PANEL_WIDTH = 250
MOVE_LOG_PANEL_HEIGHT = BOARD_HEIGHT
DIMENSION = 8
SQUARE_SIZE = BOARD_HEIGHT // DIMENSION
MAX_FPS = 15
IMAGES = {}


# ==========================
#     HÀM LOAD HÌNH ẢNH
# ==========================
def loadImages():
    pieces = ['wp', 'wR', 'wN', 'wB', 'wK', 'wQ', 'bp', 'bR', 'bN', 'bB', 'bK', 'bQ']
    for piece in pieces:
        IMAGES[piece] = p.transform.scale(p.image.load("images/" + piece + ".png"), (SQUARE_SIZE, SQUARE_SIZE))


# ==========================
#       MENU CHỌN CHẾ ĐỘ
# ==========================
def show_menu():
    p.init()
    screen = p.display.set_mode((BOARD_WIDTH + MOVE_LOG_PANEL_WIDTH, BOARD_HEIGHT))
    font = p.font.SysFont("Arial", 40)
    clock = p.time.Clock()
    menu_image = p.image.load("images/menu.png")
    menu_image = p.transform.scale(menu_image, (BOARD_WIDTH + MOVE_LOG_PANEL_WIDTH, BOARD_HEIGHT))

    menu_text = font.render("Select Game Mode", True, p.Color('black'))
    singleplayer_text = font.render("Singleplayer", True, p.Color('black'))
    ai_vs_ai_text = font.render("AI vs AI", True, p.Color('black'))
    multiplayer_text = font.render("Multiplayer", True, p.Color('black'))
    quit_text = font.render("Quit", True, p.Color('black'))

    single_rect = p.Rect(BOARD_WIDTH / 2 - singleplayer_text.get_width() / 2, 200, singleplayer_text.get_width(), singleplayer_text.get_height())
    ai_vs_ai_rect = p.Rect(BOARD_WIDTH / 2 - ai_vs_ai_text.get_width() / 2, 280, ai_vs_ai_text.get_width(), ai_vs_ai_text.get_height())
    multiplayer_rect = p.Rect(BOARD_WIDTH / 2 - multiplayer_text.get_width() / 2, 360, multiplayer_text.get_width(), multiplayer_text.get_height())
    quit_rect = p.Rect(BOARD_WIDTH / 2 - quit_text.get_width() / 2, 440, quit_text.get_width(), quit_text.get_height())

    running = True
    while running:
        screen.fill(p.Color("white"))
        screen.blit(menu_image, (0, 0))
        screen.blit(menu_text, (BOARD_WIDTH / 2 - menu_text.get_width() / 2, 100))
        screen.blit(singleplayer_text, single_rect)
        screen.blit(ai_vs_ai_text, ai_vs_ai_rect)
        screen.blit(multiplayer_text, multiplayer_rect)
        screen.blit(quit_text, quit_rect)

        for e in p.event.get():
            if e.type == p.QUIT:
                p.quit()
                sys.exit()
            if e.type == p.MOUSEBUTTONDOWN:
                if single_rect.collidepoint(e.pos):
                    return "singleplayer"
                elif ai_vs_ai_rect.collidepoint(e.pos):
                    return "ai_vs_ai"
                elif multiplayer_rect.collidepoint(e.pos):
                    return "multiplayer"
                elif quit_rect.collidepoint(e.pos):
                    p.quit()
                    sys.exit()

        p.display.flip()
        clock.tick(60)


# ==========================
#       VÒNG LẶP CHÍNH
# ==========================
def main():
    game_mode = show_menu()
    p.init()
    screen = p.display.set_mode((BOARD_WIDTH + MOVE_LOG_PANEL_WIDTH, BOARD_HEIGHT))
    clock = p.time.Clock()
    screen.fill(p.Color("white"))
    game_state = ChessEngine.GameState()
    valid_moves = game_state.getValidMoves()
    move_made = False
    animate = False
    loadImages()
    running = True
    square_selected = ()
    player_clicks = []
    game_over = False
    ai_thinking = False
    move_undone = False
    move_finder_process = None
    move_log_font = p.font.SysFont("Arial", 14, False, False)
    player_one = True
    player_two = False

    # Cấu hình chế độ chơi
    if game_mode == "multiplayer":
        player_two = True
    elif game_mode == "ai_vs_ai":
        player_one = False
        player_two = False
        print(" AI vs AI mode started: White=NegaMax, Black=Deep Q-Learning")

    dql_ai = ChessAI_DQL.DeepQLearningAI(state_size=64, action_size=64)

    while running:
        human_turn = (game_state.white_to_move and player_one) or (not game_state.white_to_move and player_two)

        for e in p.event.get():
            if e.type == p.QUIT:
                p.quit()
                sys.exit()
            if e.type == p.KEYDOWN and e.key == p.K_ESCAPE:
                running = False
                break
            elif e.type == p.MOUSEBUTTONDOWN and human_turn and not game_over:
                location = p.mouse.get_pos()
                col = location[0] // SQUARE_SIZE
                row = location[1] // SQUARE_SIZE
                if square_selected == (row, col) or col >= 8:
                    square_selected = ()
                    player_clicks = []
                else:
                    square_selected = (row, col)
                    player_clicks.append(square_selected)
                if len(player_clicks) == 2:
                    move = ChessEngine.Move(player_clicks[0], player_clicks[1], game_state.board)
                    for i in range(len(valid_moves)):
                        if move == valid_moves[i]:
                            game_state.makeMove(valid_moves[i])
                            move_made = True
                            animate = True
                            square_selected = ()
                            player_clicks = []
                    if not move_made:
                        player_clicks = [square_selected]

            elif e.type == p.KEYDOWN:
                if e.key == p.K_z:
                    game_state.undoMove()
                    move_made = True
                    animate = False
                    game_over = False
                    move_undone = True
                if e.key == p.K_r:
                    game_state = ChessEngine.GameState()
                    valid_moves = game_state.getValidMoves()
                    square_selected = ()
                    player_clicks = []
                    move_made = False
                    animate = False
                    game_over = False
                    move_undone = True

        # SINGLEPLAYER
        if not game_over and not human_turn and not move_undone and game_mode == "singleplayer":
            if not ai_thinking:
                ai_thinking = True
                return_queue = Queue()
                move_finder_process = Process(target=ChessAI.findBestMove, args=(game_state, valid_moves, return_queue))
                move_finder_process.start()
            if not move_finder_process.is_alive():
                ai_move = return_queue.get()
                if ai_move is None:
                    ai_move = ChessAI.findRandomMove(valid_moves)
                game_state.makeMove(ai_move)
                move_made = True
                animate = True
                ai_thinking = False

        # AI vs AI
        elif not game_over and not move_undone and game_mode == "ai_vs_ai":
            if not ai_thinking:
                ai_thinking = True
                return_queue = Queue()
                if game_state.white_to_move:
                    move_finder_process = Process(target=ChessAI.findBestMove, args=(game_state, valid_moves, return_queue))
                else:
                    move_finder_process = Process(target=ChessAI_DQL.findBestMove, args=(game_state, valid_moves, return_queue))
                move_finder_process.start()

            if not move_finder_process.is_alive():
                ai_move = return_queue.get()
                if ai_move is None:
                    ai_move = ChessAI.findRandomMove(valid_moves)
                game_state.makeMove(ai_move)
                move_made = True
                animate = True
                ai_thinking = False

        # Cập nhật sau khi di chuyển
        if move_made:
            if animate:
                animateMove(game_state.move_log[-1], screen, game_state.board, clock)
            valid_moves = game_state.getValidMoves()
            move_made = False
            animate = False
            move_undone = False

        drawGameState(screen, game_state, valid_moves, square_selected)

        if not game_over:
            drawMoveLog(screen, game_state, move_log_font)

        # KẾT THÚC TRẬN
        if game_state.checkmate or game_state.stalemate:
            game_over = True
            winner = "Draw"
            if game_state.checkmate:
                winner = "Black" if game_state.white_to_move else "White"
            drawEndGameText(screen, f"{winner} wins by checkmate" if winner != "Draw" else "Stalemate")
            print(f" Game Over - {winner} wins!")
            dql_ai.replay()

            # Tự động reset ván mới
            p.display.flip()
            p.time.wait(1500)
            game_state = ChessEngine.GameState()
            valid_moves = game_state.getValidMoves()
            game_over = False
            move_made = False
            animate = False
            move_undone = False
            continue

        clock.tick(MAX_FPS)
        p.display.flip()


# ==========================
#        HỖ TRỢ VẼ
# ==========================
def drawGameState(screen, game_state, valid_moves, square_selected):
    drawBoard(screen)
    highlightSquares(screen, game_state, valid_moves, square_selected)
    drawPieces(screen, game_state.board)


def drawBoard(screen):
    global colors
    colors = [p.Color(200, 150, 100), p.Color(120, 80, 40)]
    for row in range(DIMENSION):
        for col in range(DIMENSION):
            color = colors[((row + col) % 2)]
            p.draw.rect(screen, color, p.Rect(col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE))


def highlightSquares(screen, game_state, valid_moves, square_selected):
    if len(game_state.move_log) > 0:
        last_move = game_state.move_log[-1]
        s = p.Surface((SQUARE_SIZE, SQUARE_SIZE))
        s.set_alpha(100)
        s.fill(p.Color('green'))
        screen.blit(s, (last_move.end_col * SQUARE_SIZE, last_move.end_row * SQUARE_SIZE))
    if square_selected != ():
        row, col = square_selected
        if game_state.board[row][col][0] == ('w' if game_state.white_to_move else 'b'):
            s = p.Surface((SQUARE_SIZE, SQUARE_SIZE))
            s.set_alpha(100)
            s.fill(p.Color('blue'))
            screen.blit(s, (col * SQUARE_SIZE, row * SQUARE_SIZE))
            s.fill(p.Color('yellow'))
            for move in valid_moves:
                if move.start_row == row and move.start_col == col:
                    screen.blit(s, (move.end_col * SQUARE_SIZE, move.end_row * SQUARE_SIZE))


def drawPieces(screen, board):
    for row in range(DIMENSION):
        for col in range(DIMENSION):
            piece = board[row][col]
            if piece != "--":
                screen.blit(IMAGES[piece], p.Rect(col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE))


def drawMoveLog(screen, game_state, font):
    move_log_rect = p.Rect(BOARD_WIDTH, 0, MOVE_LOG_PANEL_WIDTH, MOVE_LOG_PANEL_HEIGHT)
    p.draw.rect(screen, p.Color('black'), move_log_rect)
    move_log = game_state.move_log
    move_texts = []
    for i in range(0, len(move_log), 2):
        move_string = str(i // 2 + 1) + '. ' + str(move_log[i]) + " "
        if i + 1 < len(move_log):
            move_string += str(move_log[i + 1]) + "  "
        move_texts.append(move_string)
    padding, text_y = 5, 5
    for move_string in move_texts:
        text_object = font.render(move_string, True, p.Color('white'))
        screen.blit(text_object, (BOARD_WIDTH + padding, text_y))
        text_y += text_object.get_height() + 2


def drawEndGameText(screen, text):
    font = p.font.SysFont("Helvetica", 32, True, False)
    text_object = font.render(text, False, p.Color("gray"))
    text_location = p.Rect(0, 0, BOARD_WIDTH, BOARD_HEIGHT).move(BOARD_WIDTH / 2 - text_object.get_width() / 2,
                                                                 BOARD_HEIGHT / 2 - text_object.get_height() / 2)
    screen.blit(text_object, text_location)
    text_object = font.render(text, False, p.Color('black'))
    screen.blit(text_object, text_location.move(2, 2))


def animateMove(move, screen, board, clock):
    global colors
    d_row = move.end_row - move.start_row
    d_col = move.end_col - move.start_col
    frames_per_square = 10
    frame_count = (abs(d_row) + abs(d_col)) * frames_per_square
    for frame in range(frame_count + 1):
        row = move.start_row + d_row * frame / frame_count
        col = move.start_col + d_col * frame / frame_count
        drawBoard(screen)
        drawPieces(screen, board)
        color = colors[(move.end_row + move.end_col) % 2]
        end_square = p.Rect(move.end_col * SQUARE_SIZE, move.end_row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE)
        p.draw.rect(screen, color, end_square)
        if move.piece_captured != '--':
            screen.blit(IMAGES[move.piece_captured], end_square)
        screen.blit(IMAGES[move.piece_moved], p.Rect(col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE))
        p.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
