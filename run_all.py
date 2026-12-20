# Jalankan ke-25 program sekaligus. Grafik tersimpan di folder masing-masing dan teks
# keluaran disalin ke <folder>/output_program.txt.
#   python run_all.py          -> semua folder
#   python run_all.py 05 24    -> hanya folder yang diawali 05 dan 24
import os
import subprocess
import sys
import time

AKAR = os.path.dirname(os.path.abspath(__file__))
folder = sorted(f for f in os.listdir(AKAR) if f[:2].isdigit() and os.path.isfile(os.path.join(AKAR, f, "main.py")))
if sys.argv[1:]:
    folder = [f for f in folder if any(f.startswith(a) for a in sys.argv[1:])]
env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")   # Agg: grafik disimpan, tidak ditampilkan
gagal = []
for f in folder:
    mulai = time.perf_counter()
    hasil = subprocess.run([sys.executable, "main.py"], cwd=os.path.join(AKAR, f), env=env,
                           capture_output=True, text=True, encoding="utf-8")
    with open(os.path.join(AKAR, f, "output_program.txt"), "w", encoding="utf-8") as fh:
        fh.write(hasil.stdout)
    print(f"{'OK   ' if hasil.returncode == 0 else 'GAGAL'} {f:34s} {time.perf_counter() - mulai:5.1f} detik")
    if hasil.returncode != 0:
        gagal.append(f)
        print(hasil.stderr[-1500:])
print("Semua program berhasil." if not gagal else f"Gagal: {gagal}")
