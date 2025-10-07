import time
import threading
import multiprocessing

def find_prime_numbers(start,end):
    primes = []
    for num in range(start,end):
        if num > 1:
            for i in range(2,int(num ** 0.5) +1):
                if num % i == 0:
                    break
            else:
                primes.append(num)
    return primes


#threading
def threaded_execution():
    thread1 = threading.Thread(target= find_prime_numbers, args=(2,50000))
    thread2 = threading.Thread(target= find_prime_numbers,args=(50000,100000))

    start_time = time.time()

    thread1.start()
    thread2.start()

    thread1.join()
    thread2.join()

    end_time = time.time()

    print(f"threading süresi: {end_time - start_time: .2f} saniye")

#multiprocessing
def multiprocess_execution():
    process1=multiprocessing.Process(target=find_prime_numbers,args=(2,50000))
    process2=multiprocessing.Process(target=find_prime_numbers,args=(50000,100000))

    start_time=time.time()

    process1.start()
    process2.start()

    process1.join()
    process2.join()

    end_time=time.time()

    print(f"multiprocessing süresi: {end_time - start_time: .2f} saniye")

if __name__ == "__main__":
    print("threading ile çalıştırılıyor...")
    threaded_execution()

    print("multiprocessing ile çalıştırılıyor...")
    multiprocess_execution()  
          