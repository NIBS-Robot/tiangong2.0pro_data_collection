from pydantic_ai import Agent, BinaryContent
from pydantic import BaseModel
from pathlib import Path
from typing import Literal


class ChessBoardState(BaseModel):
    chessboard_squares: list[tuple[int, int]]  # (x, y) x is the column, y is the row
    chessboard_status: list[list[Literal["empty", "blue", "orange"]]]


agent = Agent(
    "google-gla:gemini-2.5-pro",
    system_prompt="""
    You are a chessboard recognizer. You are given an image of a chessboard.
     You need to recognize the chessboard and return the positions of the chessboard squares as well as the state of each grid on the chessboard.
     The positions of the chessboard squares are given by the coordinates (x, y) on the four corners of the chessboard.
     The state of each grid can be one of the following:
     - "empty" if the grid is empty
     - "blue" if the grid contains a blue piece
     - "orange" if the grid contains an orange piece
     The chessboard is 3x3, with the center grid being the center of the chessboard.
     The chessboard is oriented with the top left grid being the top left of the chessboard.
    """,
    output_type=ChessBoardState,
    output_retries=3,
)

image_bytes = Path("/home/cc/1751405363601.jpg").read_bytes()
result = agent.run_sync(
    [
        "I have an image of a chessboard. Please identify the positions of the chessboard squares and the pieces on the chessboard.",
        BinaryContent(
            data=image_bytes,
            media_type="image/jpeg",
        ),
    ]
)

print(result)
