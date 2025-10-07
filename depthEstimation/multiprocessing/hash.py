import hashlib
import itertools
import multiprocessing
import time

HASHED_PASSWORD = hashlib.sha256("abc124".encode()).hexdigest()

CHARSET = "abcdefghijklmnopqrstuvwxyz0123456789"

MAX_LENGTH = 6

def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()

def brute_force_worker(start,end,queue):
    for length in range(1,MAX_LENGTH + 1):
        for attempt in itertools.islice(itertools.product(CHARSET,repeat=length), start, end):
            attempt_str = ''.join(attempt)
            if hash_text(attempt_str) == HASHED_PASSWORD:
                queue.put(attempt_str)
                return

def parallel_brute_force():
    """Multiprocessing ile paralel brute-force saldırısı"""
    num_processes = multiprocessing.cpu_count()
    queue= multiprocessing.Queue()

    total_attempts = len(CHARSET) ** MAX_LENGTH
    step = total_attempts # num_processes
    ranges = [(i * step,(i+1) * step) for i in range(num_processes)]
    ranges[-1] = (ranges[-1][0],total_attempts)

    processes =[]
    for start, end in ranges:
        p= multiprocessing.Process(target=brute_force_worker, args=(start, end, queue))
        processes.append(p)
        p.start()

    found_password = None
    while True:
        if not queue.empty():
            found_password = queue.get()
            break
        if all(not p.is_alive() for p in processes):
            break

    for p in processes:
        p.terminate()

    return found_password

if __name__ == "__main__":
    start_time = time.time()
    cracked_password = parallel_brute_force()

    end_time = time.time()

    if cracked_password:
        print(f"Şifre kırıldı: {cracked_password}")
    else:
        print("Şifre kırılamadı")

    print(f"Geçen süre: {end_time - start_time:.2f} saniye")                    