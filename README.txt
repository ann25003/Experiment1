Data (put under ./data):
  data/house1_power_blk1.csv        RAE, House 1, block 1 (mains power)
  data/house1_energy_blk1.csv       RAE, House 1, block 1 (hourly energy)
  data/Dataset/                     MoveSmart (P1-..., P10-... folders)
  data/hh-08/smartmeter.csv         household water data, hh-08

Run:
  python run_power.py               writes R.json
  python register_check.py          writes register.json
  python load_acc.py                writes segs.pkl
  python run_acc.py                 writes acc_res.json
  python run_water.py 99.9          writes water_res.json
  python make_stream.py             writes t.bin, y.bin (needs segs.pkl)
  gcc -O2 -o bench bench.c -lm      timing benchmark
  ./bench

Python 3; versions used are in requirements.txt.
