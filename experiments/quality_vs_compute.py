"""Compare the same evaluators with deadlines checked between simulations."""
from accuracy_vs_search import measure
from pilot_io import arguments


if __name__ == "__main__":
    measure(arguments(__doc__), "seconds")
