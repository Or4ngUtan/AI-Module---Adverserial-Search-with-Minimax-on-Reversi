from sys import argv
from contextlib import redirect_stdout
import copy
from dataclasses import dataclass
from collections.abc import Callable
from collections.abc import Iterable, Sequence
from typing import Any
import numpy as np
from enum import Enum

class Players(Enum):
    EMPTY = 0
    P1 = 1
    P2 = 2

#This class will aggregate data about a possible move. It is mainly for efficiency, as it takes some computation to 
# determine which tiles will be effected by a move, but this computation is also needed to determine if a move is even legal
@dataclass
class Move:
    player_val : Players
    coords : tuple[int,int] | None # coordinates of the empty tile in which the new disc will be put, or None if it is a pass move
    affected_tiles : set[tuple[int,int]] #this does not have an effect on the predictabiity/reproducability of the runs

class Reversi:
    #static vars
    BOARD_DIM = 8
    clockwise_coords = ((-1,-1), (-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1)) #that will be the order in which we test an empty tile's directions for possible moves
    players_dict = {Players.EMPTY: "-", Players.P1 : "x", Players.P2: "o"}
    
    #instance vars
    curr_state : np.ndarray #the type of the states, along with the initial state and the transition function, comprise the states' space
    curr_player : Players
    prev_move : tuple | None #the coordinates of the previous move, passes will not update this. None on state 0
    prev_turn_was_pass : bool
    empty_touching_tiles: list #this will save the set of all tiles that are both empty, and adjacent to an non-empty tile. It'll help save computation when checking for the possible moves at each state
    #the above is a list - results in a consistent selection on each run of the game, given the same moves
    turns_done : int
    game_ended : bool

    def __init__(self):
        self.curr_state = np.full((Reversi.BOARD_DIM, Reversi.BOARD_DIM), Players.EMPTY.value, dtype=np.uint8)
        #now we construct the initial state: populate the central 2 * 2 square with the correct discs
        half_dim = int(Reversi.BOARD_DIM / 2) - 1
        self.curr_state[half_dim : half_dim + 2, half_dim : half_dim + 2] = [[Players.P1.value, Players.P2.value], [Players.P2.value, Players.P1.value]] #this is the initial state
        self.prev_move = None
        self.curr_player = Players.P1
        self.turns_done = 0
        self.prev_turn_was_pass = False
        self.game_ended = False
        self.updateEmptyTouchingTiles()

    # a static utility function that gets the coordinates of a tile by source and offset
    @staticmethod
    def offsetTile(src_tile : tuple, offset: tuple):
        return src_tile[0] + offset[0], src_tile[1] + offset[1]

    # a utility function that determines if a given coordinates-tuple is within the board's bounds
    @staticmethod
    def isWithinArrBounds(tpl : tuple) -> bool:
        for coord in tpl: #square board
            if coord < 0 or coord >= Reversi.BOARD_DIM:
                return False
        return True

    def getOtherPlayer(self):
        ret = Players.P1
        if self.curr_player == Players.P1:
            ret = Players.P2
        return ret
    
    def flipPlayer(self):
        self.curr_player = self.getOtherPlayer()

    def numOfDiscs(self, player: Players) -> int: #that is also the utility function at the end of the game
            return int(np.count_nonzero(self.curr_state == player.value))
        
    def printResult(self):
        p1, p2 = (self.numOfDiscs(x) for x in (Players.P1, Players.P2))
        print(f"Result - Player 1: {p1}, Player 2: {p2}, Total: {p1 + p2}")

    def drawBoard(self):
        print(f"State {self.turns_done}", end="")
        if(self.turns_done > 0):
            print(f", Last Action: Player {self.getOtherPlayer().value} ({self.players_dict[self.getOtherPlayer()]}) ", end="")
            if self.prev_turn_was_pass:
                print(f"passed", end="")
            else:
                print(f"moved, Action {self.prev_move}", end="")
        print()

        for row in self.curr_state:
            for cell in row:
                print(self.players_dict[Players(int(cell))], end=" ")
            print()

    #update the set of empty+touching tiles, based on the previous set and last performed move
    def updateEmptyTouchingTiles(self):
        relevant_full_tiles = list() # a list of coordinates where there are full tiles that haven't been checked for empty neighbors yet
        
        if self.turns_done == 0: # if we are at the start of the game - we should check around every full tile
            for i in range(Reversi.BOARD_DIM):
                for j in range(Reversi.BOARD_DIM):
                    if self.curr_state[i][j] > 0:
                        relevant_full_tiles.append((i, j))
            self.empty_touching_tiles = list() # the empty touching tiles list was never initiallized
        elif self.prev_move is not None: # if we are to update after a move - all empty-touching tiles are already considered, except those round the newly added disc
            relevant_full_tiles.append(self.prev_move)
            self.empty_touching_tiles.remove(self.prev_move) # the previous move had filled this coordinates

        for full_tile in relevant_full_tiles:
            for offset in Reversi.clockwise_coords: #only the tiles surrounding the relevant full tiles might become new empty-touching tiles
                candid_coord = Reversi.offsetTile(full_tile, offset)
                if (Reversi.isWithinArrBounds(candid_coord) 
                    and self.curr_state[candid_coord] == 0
                    and candid_coord not in self.empty_touching_tiles):
                    self.empty_touching_tiles.append(candid_coord)
    
    #the next func will check if putting a disc at the candidate coordinates is legal for the current player and state, 
    #if this is not a legal move, it returns None
    #otherwise, it will return a Move object that contains a set (order doesn't matter) of tiles that should have their color changed to the current player's,
    # *if* the move was to actually happen. but will not actually commence the changes.
    def isLegalMove(self, candid_coords : tuple) -> Move | None: 
        # if this is a legal move we return a Move object, None Otherwise
        if (not Reversi.isWithinArrBounds(candid_coords) or
            self.curr_state[candid_coords] != 0): #the candidate position is not even empty
                return None
        
        tiles_to_flip = set()
        this_p_val, other_p_val = self.curr_player.value, self.getOtherPlayer().value
        for offset in Reversi.clockwise_coords:
            adj_tile_coords = Reversi.offsetTile(candid_coords, offset)
            if ((not Reversi.isWithinArrBounds(adj_tile_coords)) or
                self.curr_state[adj_tile_coords] != other_p_val): #the adjacent tile on this direction is not the opposite color
                continue
            tiles_on_this_dir = set()
            tiles_on_this_dir.add(adj_tile_coords)
            add_dir = False
            
            while True: #a do-while loop
                adj_tile_coords = Reversi.offsetTile(adj_tile_coords, offset)
                if not Reversi.isWithinArrBounds(adj_tile_coords): #we've reached the edge of the board and did not see the current player's color
                    break
                next_tile_val = self.curr_state[adj_tile_coords]
                if next_tile_val == other_p_val:
                    tiles_on_this_dir.add(adj_tile_coords)
                else:
                    if next_tile_val == this_p_val:
                        add_dir = True
                    #otherwise it means we have reached an empty tile, 
                    # so that this sequence does not end in the current player's color, and it is not relevant
                    break #anyway we have ended the sequence of the opponent's discs in this direction

            if add_dir:
                tiles_to_flip.update(tiles_on_this_dir)

        if len(tiles_to_flip) > 0: #in at least one of the clockwise directions, we have found a sequence that starts with the opposite player's color and ends with the current's
            tiles_to_flip.add(candid_coords) #we have to remember to add the empty tile itself
            return Move(self.curr_player, candid_coords, tiles_to_flip) #tiles_to_flip are all coordinates that should be colored with the current player's color if the candidate move was to take place
        return None

    #this function returns the (x, y) coordinates that detail the next possible move according to our predefined order 
    # we do this by iterating on all of the empty+touching cells we have accumulated so far (older ones first), and check the neighbors of each of them, in a clockwise order
    #it may return an empty list and so there are no possible moves (pass will be checked later and may result in ending the game)
    #modification: pass is ALSO considered a legal move, with Move.coords of None
    def getPossibleMoves(self) -> list[Move]:
        ret_list = list()

        if self.game_ended or len(self.empty_touching_tiles) == 0:
            return ret_list
        
        for empty_tile in self.empty_touching_tiles:
            # print(f"trying tile: {empty_tile}")
            move = self.isLegalMove(empty_tile)
            if move is not None:
                ret_list.append(move)
        if len(ret_list) == 0:
            ret_list.append(Move(self.curr_player, None, set())) # append a pass move
        return ret_list

    #the next will be called when a legal next move was selected, from commenceMove,
    #it will receive a set of coordinates that corresponds to all tiles that should be painted with the current player's discs, assuming a legal move,
    #and put the current plyer's value in them
    #(the job of finding all of the tiles that should be changed was lready done by isMoveLegal)
    def propagateColor(self, tiles_to_set : set): 
        for coords in tiles_to_set:
            self.curr_state[coords] = self.curr_player.value

    #this is for both actual moves and passes
    def commenceMove(self, move : Move):
        if self.game_ended or len(self.empty_touching_tiles) == 0:
            return
        
        if move.coords is not None:
            self.propagateColor(move.affected_tiles)
            self.prev_move = move.coords
            self.updateEmptyTouchingTiles()
            if len(self.empty_touching_tiles) == 0:
                self.game_ended = True
            self.prev_turn_was_pass = False
        else: # if pass
            if self.prev_turn_was_pass: # if a second pass
                self.game_ended = True
            self.prev_turn_was_pass = True
        
        self.flipPlayer()
        self.turns_done += 1 # pass also counts as a turn

    #the following does the next natural move - either by the predefined order (if no "policy" function is presented),
    #or according to a policy function, that receives the state, and the list of possible moves, and returns a move that it has chosen to take
    #if the only option is pass, the policy function won't even be invoked - there is no need to
    def doNextNaturalMove(self, policy = None):
        if self.game_ended or len(self.empty_touching_tiles) == 0:
            return

        possib_moves = self.getPossibleMoves() #will always be at least of len 1 if not self.game_ended
        if policy is None or len(possib_moves) == 1: # exactly one option (either an actual move or a pass). no importance for any policy here
            self.commenceMove(possib_moves[0])
        else:
            chosen_move : Move = policy(self, possib_moves)
            self.commenceMove(chosen_move)

    #takes all branches and a father state, and returns a list of deep-copied Reversi instances that represent the game after taking the branch
    @staticmethod
    def getAllBranches(father : Reversi, possib_moves : list[Move] | None = None) -> list[Reversi] | None: # the optional possib_moves argument is to save computation if it was already calculated
        if father.game_ended:
            return None
        
        if possib_moves is None:
            possib_moves = father.getPossibleMoves()

        list_of_branches = list()
        for move in possib_moves:
            branch : Reversi = copy.deepcopy(father)
            branch.commenceMove(move)
            list_of_branches.append(branch)
        return list_of_branches

#my heuristic:
# the heuristic has 2 parts, whose weight reciprocate dinamically according to the evolving number of overall tiles occupied

# the first part, which is dominant while few tiles are occupied: 
# "the number of unique tiles that we can capture with any of our moves"
# More accurately: unite all tiles that can be captured by us, in any single one of our moves, into a set, and determine its size
# if one move captures x tiles, and another move captures distinct y tiles, the count will benefit x + y from these two
# but if one move captures x tiles, and the other captures the same tiles but one, the count will benefit x + 1.
# this gives some indication of how many options OR powerful single moves do we have. it balances between the two rather than focusing on only one of them
# do the same for the opponent - we do not want to increase our count if it increases oure opponent's even more
# then, to normalize the figure, we will first deduct our figure from the same figure of the opponent, and divide by 64
# like this we will get a value from -1 to 1

# the second part, that is dominant towards the end: number of my tiles with "my" discs
# that is trivial and aligns with the metric of the end-game
# to normalize, we again deduct the opponent's figure from ours, and again divide by 64

# to dynamically balance between the two features, we will assign complementing weights to the features based on the number of empty tiles remaining
# like that, we also align perfectly with the end-game goal: the only thing that matters then is the disc count

#helper functions for the heuristic
class MyHeuristic:
    all_tiles = Reversi.BOARD_DIM * Reversi.BOARD_DIM * 1.0 #so it'll be float

    @staticmethod
    def calcWeights(state : Reversi) -> tuple:
        empty_tiles = np.count_nonzero(state.curr_state == Players.EMPTY.value)
        w_num_capturable_tiles = empty_tiles / MyHeuristic.all_tiles
        w_num_existing_disc_count = 1 - w_num_capturable_tiles
        return w_num_capturable_tiles, w_num_existing_disc_count

    @staticmethod
    def countCapturableTiles(state: Reversi) -> int:
        possib_moves = state.getPossibleMoves()
        if len(possib_moves) == 0: # no possible moves
            return 0

        union_set = set()
        for move in possib_moves:
            affected_tiles = move.affected_tiles #this is a set
            union_set.update(affected_tiles)

        return len(union_set) #we could deduct the number of empty tiles, but it actually gives indication for the number of possible moves

    @staticmethod
    def calcFeature_capturableTiles(state: Reversi) -> float:
        curr_player_count = MyHeuristic.countCapturableTiles(state)
        state.flipPlayer()
        other_player_count = MyHeuristic.countCapturableTiles(state)
        state.flipPlayer()
        return curr_player_count - other_player_count

    @staticmethod
    def calcFeature_existingDiscs(state: Reversi) -> float:
        this_player_count = state.numOfDiscs(state.curr_player)
        other_player_count = state.numOfDiscs(state.getOtherPlayer())
        return this_player_count - other_player_count
    
    @staticmethod
    def calcHeurVal(state: Reversi, max_player: Players) -> float:
        part_existing_discs = MyHeuristic.calcFeature_existingDiscs(state)
        part_capturable_tiles = MyHeuristic.calcFeature_capturableTiles(state)
        weights = MyHeuristic.calcWeights(state)
        
        sign = 1
        if(max_player != state.curr_player):
            sign = -1

        #since both of the features of the heuristic are completely complementary between the two players,
        #we can deduce that the heuristic value of one player is exactly the negative of the other
        return sign * (weights[0] * part_capturable_tiles + weights[1] * part_existing_discs) / MyHeuristic.all_tiles

#this is a policy function that we will provide "doNextNaturalMove" with, 
# for the game with the heuristic function activated over a horizon of 1
#as a policy function, it gets the state and the set of possible moves,
#and returns the move that maximizes the heuristic value for the current player
def policy_heuristicHorizon1(state : Reversi, moves : list[Move]) -> Move | None:
    if state.game_ended or len(moves) == 0:
        return None
    elif len(moves) == 1: # nothing to choose from
        return moves[0]
    
    branches : Any = Reversi.getAllBranches(state, moves)
    best_branch_ind = -1
    best_heur_val : float
    for i, branch in enumerate(branches):
        curr_heur_val = MyHeuristic.calcHeurVal(branch, state.curr_player)
        if best_branch_ind == -1 or curr_heur_val > best_heur_val:
            best_branch_ind = i
            best_heur_val = curr_heur_val

    # print(f"best move now, is for player {state.curr_player} ({state.players_dict[state.curr_player]}) to play: {moves[optimum_ind].coords}")
    return moves[best_branch_ind]


#recursive minimax helper function
def minimaxRecursiveHelper(prev_move: Any, curr_node : Reversi, depth : int, root_player : Players, is_level_max : bool) -> tuple[Move,float]:
    global MINIMAX_HORIZON
    possible_moves : list[Move] = list()
    if not(curr_node.game_ended or depth == MINIMAX_HORIZON):
        possible_moves = curr_node.getPossibleMoves()
    if len(possible_moves) == 0: #either because there is only one move available or we reached the horizon
        return prev_move, MyHeuristic.calcHeurVal(curr_node, root_player)
    else:
        local_optimum : Any = None #will be float 
        optimal_move : Move
        branches : Any = Reversi.getAllBranches(curr_node, possible_moves)
        for branch, move in zip(branches, possible_moves):
            branch_val = minimaxRecursiveHelper(move, branch, depth + 1, root_player, not(is_level_max))[1]
            if (local_optimum is None 
                or (is_level_max and branch_val > local_optimum)
                or (not is_level_max and branch_val < local_optimum)):
                local_optimum = branch_val
                optimal_move = move
    return optimal_move, local_optimum

def policy_minimaxHorizonK(state : Reversi, moves : list[Move]) -> Move | None: #second argument is unused
    return minimaxRecursiveHelper(None, state, 0, state.curr_player, True)[0]


def main():
    global MINIMAX_HORIZON
    with open("Output.txt", "w") as out_file:
        with redirect_stdout(out_file):
            game = Reversi()

            if "--displayAllActions" in argv:
                if(len(argv) != 3 or not argv[2].isdigit()):
                    print("usage: Reversi.py --displayAllActions <num of discs>")
                else:
                    num_discs = int(argv[2])
                    for i in range(num_discs - 4): # 4 discs at the start
                        game.doNextNaturalMove()
                    print("Player 1 - x, Player 2 - o")
                    print(f"Chosen initial move (with {num_discs} discs):")
                    game.drawBoard()
                    print(f"now displaying all possible moves for state {game.turns_done} (Player {game.curr_player}'s turn): ")
                    print()
                    branches : Any = Reversi.getAllBranches(game, game.getPossibleMoves())
                    for branch in branches:
                        branch.drawBoard()
                        branch.printResult()
                        print()
            elif "--methodical" in argv:
                if(len(argv) != 3 or not argv[2].isdigit()):
                    print("usage: Reversi.py --methodical <num of first moves to show>")
                else:
                    num_moves = int(argv[2])
                    print("game started")
                    game.drawBoard()
                    while True:
                        game.doNextNaturalMove()
                        if game.game_ended:
                            break
                        if num_moves > 0:
                            game.drawBoard()
                            num_moves -= 1
                    print()
                    print(".\n" * 3)
                    print("game ended")
                    game.drawBoard()
                    game.printResult()
            elif len(argv) > 1 and argv[1] == "H":
                    if len(argv) == 2:
                        print("game started")
                        while True:
                            # game.drawBoard()
                            game.doNextNaturalMove(policy=policy_heuristicHorizon1)
                            if game.game_ended:
                                break

                        print()
                        print(".\n" * 3)
                        print("game ended")
                        game.drawBoard()
                        game.printResult()
                    elif argv[2] == "--ahead":
                        if len(argv) != 4 or not argv[3].isdigit():
                            print("usage: Reversi.py H --ahead <size of the minimax horizon>")
                        else:
                            MINIMAX_HORIZON = int(argv[3])
                            print("game started")
                            while True:
                                game.doNextNaturalMove(policy=policy_minimaxHorizonK)
                                if game.game_ended:
                                    break
                            
                            print()
                            print(".\n" * 3)
                            print("game ended")
                            game.drawBoard()
                            game.printResult()
            else: # my addition: minimax in depth 3 vs uninformed / 1-horizon
                print("Unrecognized cli arguments format")
                print("Running minimax vs uninformed")
                MINIMAX_HORIZON = 3
                print("game started")
                inform = False # x is the informed. let's see if he wins
                while True:
                    if(inform):
                        game.doNextNaturalMove(policy=policy_minimaxHorizonK)
                    else:
                        game.doNextNaturalMove()
                    inform = not inform
                    if game.game_ended:
                        break
                
                print()
                print(".\n" * 3)
                print("game ended")
                game.drawBoard() #nice indeed
                game.printResult()
main()