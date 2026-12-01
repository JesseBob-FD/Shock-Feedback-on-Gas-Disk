# Athena++ Practice Project - Shock Feedback on Gas Disk

This assignment uses Athena++ to combine blast waves with the Keplerian accretion disk model, and investigates how shock feedback alters the morphology of the accretion disk through magnetohydrodynamic (MHD) simulations.

'''powershell
python3 configure.py --prob=shock_disk -byZJB --coord=spherical_polar -b -mpi -hdf5
--include /usr/include/hdf5/openmpi --lib_path /usr/lib/x86_64 -linux -gnu/hdf5/
openmpi
'''

