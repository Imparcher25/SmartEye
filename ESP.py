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

from supabase import create_client, Client
# Importa as bibliotecas necessárias: Flask para o servidor HTTP que recebe
# as imagens da ESP32-CAM, OpenCV (cv2) para processamento de imagem,
# YOLO (Ultralytics) para o modelo de detecção de objetos, threading para
# rodar a janela de vídeo em paralelo ao servidor, e o cliente do Supabase
# para persistir os dados de detecção no banco.

SUPABASE_URL = "https://tmdyyghaxbwtajnahvhx.supabase.co"
SUPABASE_KEY = os.getenv("SUPABASE_KEY")  # chave carregada de variável de ambiente por segurança
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
# Configura a conexão com o banco Supabase (PostgreSQL gerenciado), que
# armazena os registros de consumo do frigobar para posterior geração de conta.

log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)
# Suprime os logs padrão do Flask (werkzeug) no console, deixando visíveis
# apenas erros, para não poluir a saída com logs de requisição HTTP.

app = Flask(__name__)
model = YOLO("best.pt", verbose=False)
# Inicializa o servidor Flask e carrega o modelo YOLO já treinado
# (best.pt), responsável por identificar os produtos do frigobar nas imagens.

frame_global = None
lock = threading.Lock()
ultima_deteccao = {}
ultima_imagem_original = None
imagem_anterior = None
# Variáveis globais compartilhadas entre a thread do servidor Flask e a
# thread da janela de vídeo: frame_global guarda o último frame anotado,
# lock evita condição de corrida no acesso concorrente, ultima_deteccao
# armazena os resultados da última análise, e as duas últimas variáveis
# guardam a imagem atual e a anterior recebidas da câmera.

#---------------------- mandar para o Supabase ------------------------------------------

def mandar_para_supabase(dados_processamento):
    try:
        client_ip = request.remote_addr
        itens = dados_processamento['itens']
        # Usa o IP da ESP32-CAM como identificador do quarto (id_quarto),
        # assumindo que cada frigobar tem sua própria câmera com IP fixo.

        registro = {
            "id_quarto": client_ip,
            "created_at": dados_processamento['timestamp'],
            "quantidade_coca": itens.get('coca', 0),
            "quantidade_yopro": itens.get('yopro', 0),
            "quantidade_guarana": itens.get('guarana', 0),
        }
        # Monta o dicionário de registro a ser inserido no Supabase, mapeando
        # as classes detectadas pelo YOLO (coca, yopro, guarana) para as
        # colunas da tabela. Usa .get(..., 0) para não falhar caso algum
        # produto não tenha sido detectado naquela imagem.

        supabase.table("FrigoEye Apresentação").insert(registro).execute()
        print(f"✓ Registrado no Supabase: {registro}")
        # Insere o registro na tabela do Supabase e confirma no console.

    except Exception as e:
        print(f"x Erro Supabase: {e}")
        # Captura qualquer erro de conexão/inserção para não derrubar o
        # servidor Flask caso o Supabase esteja indisponível.
#-----------------------------------------------------------------------------------

def limpar_imagens_antigas(pasta="imagens_recebidas", manter=2):
    if not os.path.exists(pasta):
        return
    
    arquivos = glob.glob(f"{pasta}/*.jpg")
    if len(arquivos) > manter:
        arquivos.sort(key=os.path.getmtime)
        for arquivo in arquivos[:-manter]:
            os.remove(arquivo)
            print(f"Imagem antiga removida: {arquivo}")
# Função de limpeza que mantém apenas as N imagens mais recentes no disco
# (padrão: 2), ordenando por data de modificação e apagando as mais antigas.
# Evita que o armazenamento local cresça indefinidamente ao longo do tempo.

def salvar_imagem(imagem, timestamp, pasta="imagens_recebidas"):
    if not os.path.exists(pasta):
        os.makedirs(pasta)
    
    nome_arquivo = f"{pasta}/{timestamp.replace(':', '-').replace(' ', '_')}.jpg"
    cv2.imwrite(nome_arquivo, imagem)
    
    limpar_imagens_antigas(pasta, manter=2)
    
    return nome_arquivo
# Salva a imagem recebida no disco, usando o timestamp como nome do arquivo
# (com caracteres inválidos para nome de arquivo substituídos), e aciona a
# limpeza de imagens antigas logo em seguida.

def salvar_csv(dados, arquivo="deteccoes.csv"):
    arquivo_existe = os.path.isfile(arquivo)
    
    with open(arquivo, mode='a', encoding='utf-8') as file:
        file.write(f"{dados['timestamp']}, {dados['total']}")

        for classe, quantidade in dados['itens'].items():
            file.write(f", {classe}: {quantidade}")

        file.write("\n")
# Registra cada detecção em um arquivo CSV local (modo append), servindo
# como um log histórico paralelo ao banco Supabase — útil como backup ou
# para análise offline. Nota: a variável arquivo_existe é criada mas não
# utilizada; poderia ser usada para escrever um cabeçalho na primeira vez.

def processar_deteccoes(results):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    
    deteccoes = results[0].boxes
    qtd_total = len(deteccoes)
    nomes_classes = results[0].names
    # Extrai as caixas delimitadoras (bounding boxes) detectadas pelo YOLO
    # no primeiro (e único) frame processado, junto com a quantidade total
    # de objetos e o dicionário de nomes de classes do modelo.
    
    ids_classes = [int(box.cls[0]) for box in deteccoes]
    contagem = Counter(ids_classes)
    # Extrai o ID da classe de cada detecção e conta quantas vezes cada
    # classe aparece na imagem, usando Counter.
    
    itens_por_classe = {}
    for cls_id, quantidade in contagem.items():
        nome = nomes_classes[cls_id]
        itens_por_classe[nome] = quantidade
    # Converte os IDs numéricos das classes para os nomes legíveis
    # (ex: "coca", "yopro", "guarana"), montando o dicionário final de
    # contagem por produto.
    
    deteccoes_raw = []
    for box in deteccoes:
        deteccoes_raw.append({
            'classe': nomes_classes[int(box.cls[0])],
            'confianca': float(box.conf[0]),
            'bbox': box.xyxy[0].tolist()
        })
    # Guarda também o detalhamento bruto de cada detecção individual
    # (classe, confiança do modelo e coordenadas da bounding box), útil
    # para depuração e para desenhar as anotações na imagem.
    
    return {
        'timestamp': timestamp,
        'total': qtd_total,
        'itens': itens_por_classe,
        'deteccoes_raw': deteccoes_raw
    }
    # Retorna um dicionário estruturado consolidando todos os dados da
    # análise daquele frame, usado tanto para salvar no Supabase/CSV
    # quanto para exibir na janela de vídeo.

@app.route('/upload', methods=['POST'])
def upload():
    global frame_global, ultima_deteccao, ultima_imagem_original, imagem_anterior
    # Rota HTTP que recebe as imagens enviadas pela ESP32-CAM via POST.
    # Declara as variáveis globais que serão modificadas dentro da função.
    
    client_ip = request.remote_addr
    print(f"Imagem recebida de: {client_ip}")
    
    img_bytes = request.data
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    # Converte os bytes brutos recebidos no corpo da requisição HTTP em
    # uma imagem OpenCV (array numpy) decodificando o JPEG.
    
    if frame is None:
        print("Erro: Nao foi possivel decodificar a imagem")
        return "Erro", 400
    # Validação: se a decodificação falhar (imagem corrompida), retorna
    # erro HTTP 400 sem prosseguir com o processamento.
    
    if ultima_imagem_original is not None:
        imagem_anterior = ultima_imagem_original.copy()
    
    ultima_imagem_original = frame.copy()
    # Antes de sobrescrever a imagem atual, guarda uma cópia como
    # "imagem anterior" — permite comparar o estado do frigobar antes e
    # depois de uma detecção (útil para auditoria/validação visual).
    
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    caminho_imagem = salvar_imagem(frame, timestamp)
    print(f"Imagem salva em: {caminho_imagem}")
    # Persiste a imagem original recebida no disco local.
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = model(frame_rgb, conf=0.65, verbose=False)
    # Converte de BGR (padrão OpenCV) para RGB (padrão esperado pelo YOLO)
    # e executa a inferência do modelo, considerando apenas detecções com
    # confiança mínima de 65%.
    
    dados_processamento = processar_deteccoes(results)
    ultima_deteccao = dados_processamento
    # Processa os resultados brutos do YOLO em um formato estruturado e
    # atualiza a variável global com a última detecção.

    mandar_para_supabase(dados_processamento)
    # Envia o resultado da detecção para o banco de dados Supabase.

    salvar_csv(dados_processamento)
    # Registra também localmente em CSV, como redundância.
    
    print(f"Timestamp: {dados_processamento['timestamp']}")
    print(f"Total detectado: {dados_processamento['total']}")
    if dados_processamento['total'] > 0:
        print(f"Itens: {dados_processamento['itens']}")
        for det in dados_processamento['deteccoes_raw']:
            print(f"   - {det['classe']} ({det['confianca']:.2f})")
    else:
        print("Nenhum objeto detectado")
    print("")
    # Exibe no console um resumo legível da detecção, útil para
    # acompanhamento em tempo real durante testes.

    annotated_rgb = results[0].plot()
    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
    # Gera a imagem anotada (com as bounding boxes desenhadas) a partir do
    # resultado do YOLO e converte de volta para BGR para exibição no OpenCV.
    
    with lock:
        frame_global = annotated_bgr
    # Atualiza o frame global de forma thread-safe (usando lock), já que
    # essa variável é lida simultaneamente pela thread da janela de vídeo.
    
    return "OK", 200
    # Responde à ESP32-CAM confirmando o recebimento e processamento.

def mostrar_video():
    global frame_global, ultima_deteccao
    # Função executada em thread separada, responsável por exibir em uma
    # janela local o vídeo com as detecções sobrepostas em tempo real.
    
    print("Janela de video aberta. Pressione 'q' para fechar.")
    
    while True:
        if frame_global is not None:
            with lock:
                frame = frame_global.copy()
            # Faz uma cópia do frame anotado mais recente de forma segura,
            # evitando manter o lock durante toda a renderização.
            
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
            # Sobrepõe na imagem o timestamp, o total de itens detectados e
            # a contagem individual por produto, como uma espécie de HUD
            # (heads-up display) para monitoramento visual.
            
            cv2.imshow("ESP32-CAM com YOLO", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        # Loop contínuo de exibição; encerra ao pressionar 'q'.
    
    cv2.destroyAllWindows()
    print("Janela fechada")

@app.route('/imagem_atual', methods=['GET'])
def imagem_atual():
    global ultima_imagem_original
    
    if ultima_imagem_original is None:
        return "Sem imagem", 404
    
    _, img_encoded = cv2.imencode('.jpg', ultima_imagem_original)
    return img_encoded.tobytes(), 200, {'Content-Type': 'image/jpeg'}
# Rota GET que expõe a última imagem original recebida, codificada como
# JPEG, permitindo consulta externa (ex: dashboard) via HTTP.

@app.route('/imagem_anterior', methods=['GET'])
def imagem_anterior_route():
    global imagem_anterior
    
    if imagem_anterior is None:
        return "Sem imagem anterior", 404
    
    _, img_encoded = cv2.imencode('.jpg', imagem_anterior)
    return img_encoded.tobytes(), 200, {'Content-Type': 'image/jpeg'}
# Rota GET análoga, mas expõe a penúltima imagem recebida — permite
# comparação visual entre o estado anterior e atual do frigobar.

@app.route('/imagem_anotada', methods=['GET'])
def imagem_anotada():
    global frame_global
    
    if frame_global is None:
        return "Sem imagem", 404
    
    _, img_encoded = cv2.imencode('.jpg', frame_global)
    return img_encoded.tobytes(), 200, {'Content-Type': 'image/jpeg'}
# Rota GET que expõe a imagem já anotada pelo YOLO (com bounding boxes),
# útil para validação visual do funcionamento do modelo remotamente.

threading.Thread(target=mostrar_video, daemon=True).start()
# Inicia a thread da janela de vídeo em modo daemon (encerra automaticamente
# junto com o processo principal), rodando em paralelo ao servidor Flask.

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
        # Inicia o servidor Flask escutando em todas as interfaces de rede
        # (0.0.0.0) na porta 5000, com threaded=True para processar
        # múltiplas requisições simultaneamente (importante caso haja
        # mais de uma ESP32-CAM enviando imagens ao mesmo servidor).
    except KeyboardInterrupt:
        print("\nServidor encerrado")
        # Encerramento gracioso ao pressionar Ctrl+C.