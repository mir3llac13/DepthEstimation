import threading 
import time
def daemon_task():
  while True:
    print("daemon thread is running")
    time.sleep(1)

def normal_task():
    for i in range(3):
        print("normal thread is running")
        time.sleep(2)

    print("normal thread is finished")

daemon_thread = threading.Thread(target=daemon_task)
daemon_thread.daemon=True

normal_thread = threading.Thread(target=normal_task)

daemon_thread.start()
normal_thread.start()

time.sleep(5)

print("Main thread is finished")