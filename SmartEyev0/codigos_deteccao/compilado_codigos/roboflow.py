
from flask import Flask, request, jsonify
import numpy as np
import cv2
from datetime import datetime
import logging
import os
import time
from collections import Counter

from inference_sdk import (
    InferenceHTTPClient,
    InferenceConfiguration
)

# ==========================================
# 1. CONFIGURAÇÕES GERAIS
# ==========================================

log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

app = Flask(__name__)

PASTA_IMAGENS = r"C:\imagens_recebidas"

ultima_imagem_original = None
imagem_anterior = None
imagem_com_deteccoes = None


# ==========================================
# 2. CONFIGURACOES ROBOFLOW
# ==========================================

# MANTENHA A SUA API KEY ATUAL NESTA LINHA
API_KEY = "xduDhkHygCBdZsc4520H"

WORKSPACE = "debora-de-borba-ferreira"

WORKFLOW_ID = (
    "projeto-integrativo-2-rfdetr-small-t1-"
    "vprojeto-integrativo-2-rfdetr-small-t1-logic"
)

# MANTENHA A MESMA API KEY QUE JA FUNCIONA
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="xduDhkHygCBdZsc4520H"
).configure(
    InferenceConfiguration(
        api_key_transport="header"
    )
)

print("Conexao com Roboflow inicializada!")


# ==========================================
# 3. SALVAR IMAGENS
# ==========================================

def salvar_imagem(imagem, timestamp, pasta=PASTA_IMAGENS):

    if not os.path.exists(pasta):
        os.makedirs(pasta)

    nome_arquivo = (
        f"{timestamp.replace(':', '-').replace(' ', '_')}.jpg"
    )

    caminho_completo = os.path.join(pasta, nome_arquivo)

    cv2.imwrite(caminho_completo, imagem)

    return caminho_completo


# ==========================================
# 4. EXIBIR RESULTADO DA DETECCAO
# ==========================================

def exibir_resultado(result, tempo_total):

    print("\n" + "=" * 45)
    print("          RESULTADO DA DETECCAO")
    print("=" * 45)

    try:
        dados = result[0]["predictions"]
        deteccoes = dados["predictions"]

    except (KeyError, IndexError, TypeError):
        print("\nNao foi possivel interpretar o resultado.")
        print("Estrutura recebida:", result)
        return

    if not deteccoes:

        print("\n  Nenhum produto detectado.")

        print("\n" + "-" * 45)
        print(f"  TOTAL                        0 unidades")
        print(f"  TEMPO DE PROCESSAMENTO       {tempo_total:.2f} segundos")
        print("=" * 45)

        return

    # --------------------------------------
    # LISTAGEM INDIVIDUAL DOS PRODUTOS
    # --------------------------------------

    print("\n  PRODUTOS IDENTIFICADOS\n")

    for i, produto in enumerate(deteccoes, start=1):

        nome = produto["class"]
        confianca = produto["confidence"] * 100

        print(f"  [{i}] {nome}")
        print(f"      Confianca: {confianca:.1f}%\n")

    # --------------------------------------
    # CONTAGEM POR CATEGORIA
    # --------------------------------------

    contagem = Counter(
        produto["class"] for produto in deteccoes
    )

    print("-" * 45)
    print("          RESUMO DA DETECCAO")
    print("-" * 45)

    for produto, quantidade in contagem.items():

        unidade = "unidade" if quantidade == 1 else "unidades"

        print(f"  {produto:<25} {quantidade} {unidade}")

    # --------------------------------------
    # TOTAL E TEMPO
    # --------------------------------------

    print("\n" + "-" * 45)

    print(f"  {'TOTAL':<25} {len(deteccoes)} unidades")

    print(
        f"  {'TEMPO DE PROCESSAMENTO':<25} "
        f"{tempo_total:.2f} segundos"
    )

    print("=" * 45)


# ==========================================
# 5. DESENHAR BOUNDING BOXES
# ==========================================

def desenhar_deteccoes(imagem, resultado):

    imagem_resultado = imagem.copy()

    try:
        deteccoes = resultado[0]["predictions"]["predictions"]

    except (KeyError, IndexError, TypeError):
        return imagem_resultado

    altura_imagem, largura_imagem = imagem_resultado.shape[:2]

    for produto in deteccoes:

        # Coordenadas do centro e dimensoes do box

        x = produto["x"]
        y = produto["y"]
        largura = produto["width"]
        altura = produto["height"]

        # Calcula os cantos do retangulo

        x1 = int(x - largura / 2)
        y1 = int(y - altura / 2)
        x2 = int(x + largura / 2)
        y2 = int(y + altura / 2)

        # Mantem os boxes dentro dos limites da imagem

        x1 = max(0, min(x1, largura_imagem - 1))
        y1 = max(0, min(y1, altura_imagem - 1))
        x2 = max(0, min(x2, largura_imagem - 1))
        y2 = max(0, min(y2, altura_imagem - 1))

        # Nome e confianca

        nome = produto["class"]
        confianca = produto["confidence"] * 100

        texto = f"{nome} {confianca:.1f}%"

        # Desenha o retangulo verde

        cv2.rectangle(
            imagem_resultado,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Calcula tamanho do texto

        tamanho_texto, _ = cv2.getTextSize(
            texto,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            1
        )

        largura_texto = tamanho_texto[0]
        altura_texto = tamanho_texto[1]

        # Posiciona o texto acima do box.
        # Se nao houver espaco, posiciona dentro do box.

        y_texto = y1 - 25

        if y_texto < 0:
            y_texto = y1

        # Fundo verde do texto

        cv2.rectangle(
            imagem_resultado,
            (x1, y_texto),
            (
                min(x1 + largura_texto + 6, largura_imagem - 1),
                min(y_texto + 25, altura_imagem - 1)
            ),
            (0, 255, 0),
            -1
        )

        # Escreve a identificacao

        cv2.putText(
            imagem_resultado,
            texto,
            (x1 + 3, y_texto + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1
        )

    return imagem_resultado


# ==========================================
# 6. EXECUTAR WORKFLOW ROBOFLOW
# ==========================================

def reconhecer_bebidas(caminho_imagem):

    print("\nEnviando imagem para o Roboflow...")

    inicio_inferencia = time.time()

    resultado = client.run_workflow(
        workspace_name=WORKSPACE,
        workflow_id=WORKFLOW_ID,
        images={
            "image": caminho_imagem
        },
        use_cache=False
    )

    tempo_inferencia = time.time() - inicio_inferencia

    return resultado, tempo_inferencia


# ==========================================
# 7. RECEBER FOTOS DA ESP32-CAM
# ==========================================

@app.route('/upload', methods=['POST'])
def upload():

    global ultima_imagem_original, imagem_anterior
    global imagem_com_deteccoes

    inicio = time.time()

    client_ip = request.remote_addr

    print("\n" + "#" * 50)
    print(f"Imagem recebida de: {client_ip}")

    img_bytes = request.data

    if not img_bytes:
        return "Imagem vazia", 400

    np_arr = np.frombuffer(img_bytes, np.uint8)

    frame = cv2.imdecode(
        np_arr,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        print("Erro ao decodificar imagem")
        return "Erro ao decodificar imagem", 400

    # Atualiza imagem anterior e atual

    if ultima_imagem_original is not None:
        imagem_anterior = ultima_imagem_original.copy()

    ultima_imagem_original = frame.copy()

    # Salva fotografia

    timestamp = datetime.now().strftime(
        '%Y-%m-%d %H:%M:%S.%f'
    )[:-3]

    caminho_imagem = salvar_imagem(
        frame,
        timestamp
    )

    print(f"Imagem salva em: {caminho_imagem}")

    # Executa reconhecimento no Roboflow

    try:

        resultado, tempo_inferencia = reconhecer_bebidas(
            caminho_imagem
        )

        # Gera imagem com bounding boxes

        imagem_com_deteccoes = desenhar_deteccoes(
            frame,
            resultado
        )

        tempo_total = time.time() - inicio

        # Exibe resultado organizado no terminal

        exibir_resultado(
            resultado,
            tempo_total
        )

        # Retorna o resultado original para o cliente HTTP

        return jsonify({
            "status": "sucesso",
            "tempo_segundos": round(tempo_total, 2),
            "resultado": resultado
        }), 200

    except Exception as e:

        print("\nERRO NA INFERENCIA ROBOFLOW:")
        print(str(e))

        tempo_total = time.time() - inicio

        return jsonify({
            "status": "imagem_salva",
            "erro_inferencia": str(e),
            "tempo_segundos": round(tempo_total, 2)
        }), 200


# ==========================================
# 8. VISUALIZAR IMAGEM ATUAL
# ==========================================

@app.route('/imagem_atual', methods=['GET'])
def imagem_atual():

    global ultima_imagem_original

    if ultima_imagem_original is None:
        return "Sem imagem", 404

    _, img_encoded = cv2.imencode(
        '.jpg',
        ultima_imagem_original
    )

    return (
        img_encoded.tobytes(),
        200,
        {'Content-Type': 'image/jpeg'}
    )


# ==========================================
# 9. VISUALIZAR IMAGEM ANTERIOR
# ==========================================

@app.route('/imagem_anterior', methods=['GET'])
def imagem_anterior_route():

    global imagem_anterior

    if imagem_anterior is None:
        return "Sem imagem anterior", 404

    _, img_encoded = cv2.imencode(
        '.jpg',
        imagem_anterior
    )

    return (
        img_encoded.tobytes(),
        200,
        {'Content-Type': 'image/jpeg'}
    )


# ==========================================
# 10. VISUALIZAR IMAGEM COM DETECCOES
# ==========================================

@app.route('/imagem_detectada', methods=['GET'])
def imagem_detectada():

    global imagem_com_deteccoes

    if imagem_com_deteccoes is None:
        return "Sem imagem com deteccoes", 404

    _, img_encoded = cv2.imencode(
        '.jpg',
        imagem_com_deteccoes
    )

    return (
        img_encoded.tobytes(),
        200,
        {'Content-Type': 'image/jpeg'}
    )


# ==========================================
# 11. INICIALIZACAO DO SERVIDOR
# ==========================================

if __name__ == '__main__':

    try:

        print("\nServidor FrigoEye iniciado!")
        print("Aguardando fotos da ESP32-CAM...")
        print("-" * 50)

        print("Rotas disponiveis:")
        print("  /upload - recebe e reconhece imagens")
        print("  /imagem_atual - ultima imagem recebida")
        print("  /imagem_anterior - imagem anterior")
        print("  /imagem_detectada - imagem com bounding boxes")

        print("-" * 50)

        app.run(
            host='0.0.0.0',
            port=5000,
            debug=False,
            threaded=True
        )

    except KeyboardInterrupt:

        print("\nServidor encerrado")
