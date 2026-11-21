"""Root entry point for TAPS: Traffic Accident Prevention System."""

import multiprocessing as mp
from taps.app import main

if __name__ == "__main__":
    mp.freeze_support()
    main()
