from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    print('V10 本地结果：')
    for p in (ROOT/'05_结果'/'local_single').glob('*'): print(p)
if __name__=='__main__': main()
