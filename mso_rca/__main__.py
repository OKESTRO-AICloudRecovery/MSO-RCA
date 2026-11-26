import sys
import warnings

warnings.filterwarnings("ignore")

from .cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
