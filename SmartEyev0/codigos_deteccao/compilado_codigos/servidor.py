from flask import Flask, request
from datetime import datetime
import os

app = Flask(__name__)

# Pasta onde as fotos serão salvas (criada automaticamente no mesmo local do script)
PASTA_DESTINO = "fotos_esp32"
os.makedirs(PASTA_DESTINO, exist_ok=True)

@app.route("/upload", methods=["POST"])
def receber_foto():
    dados_imagem = request.data
    if not dados_imagem:
        return "Nenhuma imagem recebida", 400

    # Gera um nome único com data e hora (ex: foto_20261204_111530.jpg)
    nome_arquivo = datetime.now().strftime("foto_%Y%m%d_%H%M%S.jpg")
    caminho_completo = os.path.join(PASTA_DESTINO, nome_arquivo)

    with open(caminho_completo, "wb") as f:
        f.write(dados_imagem)

    print(f"Foto salva em: {caminho_completo} ({len(dados_imagem)} bytes)")
    return "OK", 200

if __name__ == "__main__":
    print(f"Servidor rodando! As fotos serao salvas na pasta '{PASTA_DESTINO}'.")
    app.run(host="172.20.10.2", port=5000)
