import autohdr
from autohdr.data import pairs, preprocess, analysis
from autohdr.models import hybridgrid, lut
from autohdr.losses import combined, color
from autohdr.utils import io, seed, torch_utils


def main():
    print("autohdr package path:", autohdr.__file__)
    # touch key modules to verify imports
    _ = pairs
    _ = preprocess
    _ = analysis
    _ = hybridgrid
    _ = lut
    _ = combined
    _ = color
    _ = io
    _ = seed
    _ = torch_utils
    print("import check OK")


if __name__ == "__main__":
    main()



