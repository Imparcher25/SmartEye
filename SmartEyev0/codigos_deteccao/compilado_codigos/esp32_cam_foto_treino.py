from flask import Flask, request
import numpy as np
import cv2
from datetime import datetime
import logging
import os

# Suprime logs do Flask
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

app = Flask(__name__)

# Pasta onde as fotos serão salvas
PASTA_IMAGENS = r"C:\imagens_recebidas"

ultima_imagem_original = None
imagem_anterior = None

def salvar_imagem(imagem, timestamp, pasta=PASTA_IMAGENS):
    if not os.path.exists(pasta):
        os.makedirs(pasta)

    nome_arquivo = f"{timestamp.replace(':', '-').replace(' ', '_')}.jpg"
    caminho_completo = os.path.join(pasta, nome_arquivo)

    cv2.imwrite(caminho_completo, imagem)

    return caminho_completo

@app.route('/upload', methods=['POST'])
def upload():
    global ultima_imagem_original, imagem_anterior

    client_ip = request.remote_addr
    print(f"Imagem recebida de: {client_ip}")

    img_bytes = request.data
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        print("Erro: nao foi possivel decodificar a imagem")
        return "Erro", 400

    if ultima_imagem_original is not None:
        imagem_anterior = ultima_imagem_original.copy()

    ultima_imagem_original = frame.copy()

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    caminho_imagem = salvar_imagem(frame, timestamp)

    print(f"Imagem salva em: {caminho_imagem}")
    print("")

    return "OK", 200

@app.route('/imagem_atual', methods=['GET'])
def imagem_atual():
    global ultima_imagem_original

    if ultima_imagem_original is None:
        return "Sem imagem", 404

    _, img_encoded = cv2.imencode('.jpg', ultima_imagem_original)
    return img_encoded.tobytes(), 200, {'Content-Type': 'image/jpeg'}

@app.route('/imagem_anterior', methods=['GET'])
def imagem_anterior_route():
    global imagem_anterior

    if imagem_anterior is None:
        return "Sem imagem anterior", 404

    _, img_encoded = cv2.imencode('.jpg', imagem_anterior)
    return img_encoded.tobytes(), 200, {'Content-Type': 'image/jpeg'}

if __name__ == '__main__':
    try:
        print("Servidor iniciado")
        print("Aguardando fotos da ESP32-CAM...")
        print("-" * 50)
        print("Rotas disponiveis:")
        print("  /upload - recebe e salva imagem")
        print("  /imagem_atual - ultima imagem recebida")
        print("  /imagem_anterior - imagem anterior")
        print("-" * 50)

        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

    except KeyboardInterrupt:
        print("\nServidor encerrado")