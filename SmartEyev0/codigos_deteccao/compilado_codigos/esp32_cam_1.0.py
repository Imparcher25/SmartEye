from flask import Flask, request
import numpy as np
import cv2
from ultralytics import YOLO
import threading
from collections import Counter
from datetime import datetime
import logging
import os
import glob

from supabase import create_client, Client # Certifique-se que esse import existe

SUPABASE_URL = "https://yrjwootjwabxsnekszyb.supabase.co"
SUPABASE_KEY = "sb_publishable_u9gIeZeq3c2xd1wmIIwviw_cpmeiIv-"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Suprime logs do Flask
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

app = Flask(__name__)
model = YOLO("best.pt", verbose=False)

# Variáveis globais
frame_global = None
lock = threading.Lock()
ultima_deteccao = {}
ultima_imagem_original = None
imagem_anterior = None

#---------------------- mandar para o Supabase ------------------------------------------

def mandar_para_supabase(dados_processamento):
    try:
        if dados_processamento['total'] == 0:
            return

        # Pega o nome do item detectado (ex: 'cerveja')
        nome_produto = list(dados_processamento['itens'].keys())[0]
        confianca_valor = dados_processamento['deteccoes_raw'][0]['confianca']
        qtd_coca = dados_processamento['itens'].get('Coca Normal', 0)
        qtd_redbull = dados_processamento['itens'].get('Red bull', 0)
        qtd_fantauva = dados_processamento['itens'].get('Fanta Uva', 0)

        # Monta o registro com os nomes exatos das suas colunas no Supabase
        client_ip = request.remote_addr
        registro = {
            "created_at": dados_processamento['timestamp'],
            "quarto_IP": client_ip,
            "quantidade": dados_processamento['total'],
            "coca": qtd_coca,
            "redbull": qtd_redbull,
            "fanta uva": qtd_fantauva,
            "confianca": confianca_valor,
            "caminho_imagem_antes": f"imagens_recebidas/{dados_processamento['timestamp']}.jpg"
        }

        # Envia para a tabela FrigoEye
        supabase.table("FrigoEye").insert(registro).execute()
        print(f"✓ Registrado no Supabase: {nome_produto}")

    except Exception as e:
        print(f"x Erro Supabase: {e}")
#-----------------------------------------------------------------------------------

#def limpar_imagens_antigas(pasta="imagens_recebidas", manter=2):
#    """Mantém apenas as 'manter' imagens mais recentes na pasta"""
#    if not os.path.exists(pasta):
#        return
    
#    arquivos = glob.glob(f"{pasta}/*.jpg")
#    if len(arquivos) > manter:
#        arquivos.sort(key=os.path.getmtime)
#        for arquivo in arquivos[:-manter]:
#            os.remove(arquivo)
#            print(f"Imagem antiga removida: {arquivo}")

def salvar_imagem(imagem, timestamp, pasta="imagens_recebidas"):
    """Salva permanentemente as imagens originais no disco"""

    if not os.path.exists(pasta):
        os.makedirs(pasta)

    nome_arquivo = f"{pasta}/{timestamp.replace(':', '-').replace(' ', '_')}.jpg"

    cv2.imwrite(nome_arquivo, imagem)

    return nome_arquivo

def salvar_csv(dados, arquivo="deteccoes.csv"):
    arquivo_existe = os.path.isfile(arquivo)
    
    with open(arquivo, mode='a', encoding='utf-8') as file:
        file.write(f"{dados['timestamp']}, {dados['total']}")

        for classe, quantidade in dados['itens'].items():
            file.write(f", {classe}: {quantidade}")

        file.write("\n")

def processar_deteccoes(results):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    
    deteccoes = results[0].boxes
    qtd_total = len(deteccoes)
    nomes_classes = results[0].names
    
    ids_classes = [int(box.cls[0]) for box in deteccoes]
    contagem = Counter(ids_classes)
    
    itens_por_classe = {}
    for cls_id, quantidade in contagem.items():
        nome = nomes_classes[cls_id]
        itens_por_classe[nome] = quantidade
    
    deteccoes_raw = []
    for box in deteccoes:
        deteccoes_raw.append({
            'classe': nomes_classes[int(box.cls[0])],
            'confianca': float(box.conf[0]),
            'bbox': box.xyxy[0].tolist()
        })
    
    return {
        'timestamp': timestamp,
        'total': qtd_total,
        'itens': itens_por_classe,
        'deteccoes_raw': deteccoes_raw
    }

@app.route('/upload', methods=['POST'])
def upload():
    global frame_global, ultima_deteccao, ultima_imagem_original, imagem_anterior
    
    client_ip = request.remote_addr
    print(f"Imagem recebida de: {client_ip}")
    
    img_bytes = request.data
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    if frame is None:
        print("Erro: Nao foi possivel decodificar a imagem")
        return "Erro", 400
    
    # Move a imagem atual para anterior
    if ultima_imagem_original is not None:
        imagem_anterior = ultima_imagem_original.copy()
    
    # Salva a nova imagem como atual
    ultima_imagem_original = frame.copy()
    
    # Salva a imagem no disco
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    caminho_imagem = salvar_imagem(frame, timestamp)
    print(f"Imagem salva em: {caminho_imagem}")
    
    # Prepara imagem para o YOLO
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = model(frame_rgb, conf=0.65, verbose=False)
    
    dados_processamento = processar_deteccoes(results)
    ultima_deteccao = dados_processamento

    # --- INSERIR AQUI ---
    mandar_para_supabase(dados_processamento) # manda para o database
    # --------------------

    salvar_csv(dados_processamento)
    
    print(f"Timestamp: {dados_processamento['timestamp']}")
    print(f"Total detectado: {dados_processamento['total']}")
    if dados_processamento['total'] > 0:
        print(f"Itens: {dados_processamento['itens']}")
        for det in dados_processamento['deteccoes_raw']:
            print(f"   - {det['classe']} ({det['confianca']:.2f})")
    else:
        print("Nenhum objeto detectado")
    print("")

    annotated_rgb = results[0].plot()
    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
    
    with lock:
        frame_global = annotated_bgr
    
    return "OK", 200

def mostrar_video():
    global frame_global, ultima_deteccao
    
    print("Janela de video aberta. Pressione 'q' para fechar.")
    
    while True:
        if frame_global is not None:
            with lock:
                frame = frame_global.copy()
            
            dados = ultima_deteccao
            
            if dados:
                timestamp_texto = dados.get('timestamp', 'N/A')
                cv2.putText(frame, timestamp_texto, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                total_texto = f"Total: {dados.get('total', 0)}"
                cv2.putText(frame, total_texto, (10, 55), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                y_pos = 80
                itens = dados.get('itens', {})
                for objeto, qtd in itens.items():
                    texto = f"{objeto}: {qtd}"
                    cv2.putText(frame, texto, (10, y_pos), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    y_pos += 25
            
            cv2.imshow("ESP32-CAM com YOLO", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()
    print("Janela fechada")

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

@app.route('/imagem_anotada', methods=['GET'])
def imagem_anotada():
    global frame_global
    
    if frame_global is None:
        return "Sem imagem", 404
    
    _, img_encoded = cv2.imencode('.jpg', frame_global)
    return img_encoded.tobytes(), 200, {'Content-Type': 'image/jpeg'}

# Inicia a thread da janela de video
threading.Thread(target=mostrar_video, daemon=True).start()

# Inicia o servidor Flask
if __name__ == '__main__':
    try:
        print("Servidor iniciado")
        print("Aguardando conexoes da ESP32-CAM...")
        print("-" * 50)
        print("Rotas disponiveis:")
        print("  /imagem_atual - Ultima imagem recebida")
        print("  /imagem_anterior - Imagem anterior")
        print("  /imagem_anotada - Ultima imagem com anotacoes")
        print("-" * 50)
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\nServidor encerrado")