import socket
from errno import EPIPE

from model_hughes import ModelHughes
from model_pensieve import ModelPensieve
from model_mamba import ModelMamba
from model_hughes_nr import ModelHughesNR

class EnvironmentCommunicator:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.server_sock = None
        self.client_sock = None
        self.client_address = None

    def setup_server(self):
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.server_sock.bind((self.host, self.port))
            self.server_sock.listen(1)
            print(f'Socket server listening on {self.host}:{self.port}...')
            return True
        except socket.error as e:
            print(f"Error setting up socket server: {e}")
            self.server_sock = None
            return False

    def accept_connection(self):
        if not self.server_sock:
            print("Server not set up. Call setup_server() first.")
            return False
        try:
            print('Waiting for incoming connections...')
            self.client_sock, self.client_address = self.server_sock.accept()
            print(f'Accepted connection from {self.client_address}')
            return True
        except socket.error as e:
            print(f"Error accepting connection: {e}")
            self.client_sock = None
            self.client_address = None
            return False

    def receive_data(self, buffer_size=1024):
        if not self.client_sock:
            return None
        try:
            data = self.client_sock.recv(buffer_size)
            if data:
                return data.decode('utf-8')
            else:
                print(f'Connection closed by {self.client_address}')
                self.close_client_connection()
                return None
        except socket.error as e:
            if e.errno == EPIPE:
                print(f"Socket error (Broken pipe) receiving data: {e}")
            else:
                print(f'Socket error receiving data: {e}')
            self.close_client_connection()
            return None

    def send_decision(self, decision_str: str):
        if not self.client_sock:
            return False
        try:
            self.client_sock.send(decision_str.encode('utf-8'))
            return True
        except socket.error as e:
            print(f'Socket error sending decision: {e}')
            if e.errno == EPIPE:
                self.close_client_connection()
            return False

    def close_client_connection(self):
        if self.client_sock:
            try:
                self.client_sock.close()
            except socket.error as e:
                print(f"Error closing client socket: {e}")
            finally:
                self.client_sock = None
                self.client_address = None
                print("Client connection closed.")

    def close_server(self):
        if self.server_sock:
            try:
                self.server_sock.close()
            except socket.error as e:
                print(f"Error closing server socket: {e}")
            finally:
                self.server_sock = None
                print("Server socket closed.")

# hughes, pensieve, mamba, hughes_nr, None
MODEL_NAME = 'pensieve'
rl_model = None

if MODEL_NAME == "hughes":
    rl_model =  ModelHughesNR(flag_train=False, flag_llm=False)
elif MODEL_NAME == "pensieve":
    rl_model =  ModelPensieve(flag_train=False)
elif MODEL_NAME == "mamba":
    rl_model =  ModelMamba(flag_train=False, training_mode='team')
elif MODEL_NAME == "hughes_llm":
    rl_model =  ModelHughesNR(flag_train=False, flag_llm=True)
else:
    rl_model =  None


def main_loop():
    if rl_model is None:
        return
    loop_count = 0
    env_comm = EnvironmentCommunicator(host='127.0.0.1', port=2345)
    if not env_comm.setup_server():
        print("Failed to setup server. Exiting.")
        return
    
    if not env_comm.accept_connection():
        if env_comm.server_sock is None:
            print("Server socket seems to be closed. Exiting main loop")
        env_comm.close_server()
        return
        
    try:
        while True:
            data = env_comm.receive_data()

            if data is None:
                print(f"Client {env_comm.client_address} disconnected or connection error")
                break

            decision = rl_model.process_and_decide(data)
            print(f"Decision: {decision}")

            if not env_comm.send_decision(decision):
                print(f"Failed to send decision to {env_comm.client_address}. Client might have disconnected.")
                break

            loop_count += 1
            if loop_count % 30 == 0:
                rl_model.save_model()
                print(f"Train for {loop_count} times: Model saved.")

    except KeyboardInterrupt:
        print("\n Receive Ctrl+C, Closing...")

    except Exception as e:
        import traceback
        traceback.print_exc()

    finally:
        if env_comm.client_sock:
            env_comm.close_client_connection()
        rl_model.save_model()
        env_comm.close_server()
        print("Main loop ended and server closed.")

if __name__ == '__main__':
    main_loop()