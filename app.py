import cv2
import numpy as np
from flask import Flask, Response, request, jsonify, render_template
import os
import json
from datetime import datetime
import time

app = Flask(__name__)

# Banco de dados NoSQL baseado em arquivo (JSON) - Não requer instalação!
DB_FILE = 'database.json'

def get_db():
    if not os.path.exists(DB_FILE):
        return {'users': [], 'alerts': []}
    with open(DB_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_db(data):
    with open(DB_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

# Garantir que os diretórios de upload existem
UPLOAD_FOLDER = 'static/assets/faces'
ALERTS_FOLDER = 'static/assets/alerts'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(ALERTS_FOLDER, exist_ok=True)

# Configurar o Reconhecedor Facial do OpenCV (LBPH)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

known_labels = {}
is_trained = False

def load_known_faces():
    global known_labels, is_trained
    faces = []
    labels = []
    known_labels = {}
    
    try:
        db = get_db()
        users = db['users']
        if not users:
            is_trained = False
            return
            
        for user in users:
            label_id = user['label_id']
            known_labels[label_id] = user['name']
            
            # Load the face image
            img_path = user['image_path']
            if os.path.exists(img_path):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = cv2.equalizeHist(img)
                    faces.append(img)
                    labels.append(label_id)
        
        if faces and labels:
            recognizer.train(faces, np.array(labels, dtype=np.int32))
            is_trained = True
        else:
            is_trained = False
            
    except Exception as e:
        print(f"Erro ao treinar o modelo: {e}")
        is_trained = False

# Carrega faces na inicialização
load_known_faces()

camera = None
last_alert_time = {}
is_recording = False
has_recorded = False
recording_start_time = 0
video_writer = None
videos_folder = r'C:\Users\walac\Videos'

def get_camera():
    global camera
    if camera is None:
        # cv2.CAP_DSHOW faz a câmera ligar instantaneamente no Windows em vez de demorar 5-10 segundos
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    return camera

def generate_frames():
    global is_recording, has_recorded, recording_start_time, video_writer
    cam = get_camera()
    
    frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cam.get(cv2.CAP_PROP_FPS))
    if fps == 0:
        fps = 20
        
    while True:
        success, frame = cam.read()
        if not success:
            break
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # scaleFactor 1.1 e minSize (30,30) para pegar rostos mais distantes/pequenos
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))

            any_recognized = False

            for (x, y, w, h) in faces:
                name = "Desconhecido"
                
                # Reconhecer apenas se o modelo estiver treinado
                if is_trained:
                    roi_gray = gray[y:y+h, x:x+w]
                    roi_gray = cv2.equalizeHist(roi_gray) # Equaliza a luz para bater com a foto de treino
                    label_id, confidence = recognizer.predict(roi_gray)
                    
                    if confidence < 115: # Limiar ajustado para o "meio-termo" perfeito (115)
                        name_str = known_labels.get(label_id, "Desconhecido")
                        name = f"{name_str} ({int(confidence)})"
                        if name_str != "Desconhecido":
                            any_recognized = True
                    else:
                        # Mostra a pontuação mesmo quando não reconhece, para ajudar no ajuste
                        name = f"Desconhecido ({int(confidence)})"
                
                # Registra o Alerta
                current_time = time.time()
                if name not in last_alert_time or (current_time - last_alert_time[name]) > 30:
                    last_alert_time[name] = current_time
                    timestamp_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    safe_name = name.replace(' ', '_')
                    filename = f"alert_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    filepath = os.path.join(ALERTS_FOLDER, filename)
                    cv2.imwrite(filepath, frame)
                    
                    try:
                        db = get_db()
                        db['alerts'].insert(0, {
                            'name': name,
                            'timestamp': timestamp_str,
                            'image': filepath.replace('\\', '/')
                        })
                        # Manter no máximo 50 alertas para não encher o JSON
                        if len(db['alerts']) > 50:
                            db['alerts'] = db['alerts'][:50]
                        save_db(db)
                    except Exception as e:
                        print(f"Erro ao salvar alerta no JSON: {e}")

                # Desenhar a caixa e o nome
                color = (0, 255, 0) if not name.startswith("Desconhecido") else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.rectangle(frame, (x, y+h), (x+w, y+h+35), color, cv2.FILLED)
                
                font = cv2.FONT_HERSHEY_DUPLEX
                cv2.putText(frame, name, (x + 6, y+h + 25), font, 0.8, (255, 255, 255), 1)

            # Lógica de Gravação de Vídeo no Primeiro Reconhecimento
            if any_recognized and not has_recorded and not is_recording:
                has_recorded = True
                is_recording = True
                recording_start_time = time.time()
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                os.makedirs(videos_folder, exist_ok=True)
                video_filename = os.path.join(videos_folder, f"reconhecimento_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi")
                video_writer = cv2.VideoWriter(video_filename, fourcc, fps, (frame_width, frame_height))

            if is_recording:
                if video_writer is not None:
                    # Desenhar um "REC" vermelho na tela para indicar gravação
                    cv2.circle(frame, (30, 30), 10, (0, 0, 255), -1)
                    cv2.putText(frame, "GRAVANDO", (50, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    video_writer.write(frame)
                
                # Para de gravar após 20 segundos
                if time.time() - recording_start_time >= 20:
                    is_recording = False
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None

            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.03)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/alertas')
def alertas():
    try:
        db = get_db()
        alerts = db.get('alerts', [])
    except Exception as e:
        print(f"Erro ao buscar alertas: {e}")
        alerts = []
    
    # Formatar o timestamp de volta para o HTML (se precisar)
    for alert in alerts:
        if isinstance(alert['timestamp'], str):
            try:
                alert['timestamp'] = datetime.strptime(alert['timestamp'], '%Y-%m-%d %H:%M:%S')
            except:
                pass

    return render_template('alertas.html', alerts=alerts)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register', methods=['POST'])
def register():
    if 'file' not in request.files or 'name' not in request.form:
        return jsonify({'error': 'Faltando arquivo ou nome'}), 400
        
    file = request.files['file']
    name = request.form['name']
    
    if file.filename == '':
        return jsonify({'error': 'Nenhum arquivo selecionado'}), 400
        
    if file:
        import unicodedata
        safe_name = unicodedata.normalize('NFKD', name).encode('ASCII', 'ignore').decode('ASCII')
        safe_name = safe_name.replace(' ', '_')
        filename = f"{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        try:
            # Processa a imagem para encontrar o rosto e salva-lo
            img = cv2.imread(filepath)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.2, 5)
            
            if len(faces) == 0:
                os.remove(filepath)
                return jsonify({'error': 'Nenhum rosto encontrado na imagem enviada. Tente outra foto mais nítida e de frente.'}), 400
                
            # Recorta a região do rosto e salva para melhorar o modelo
            (x, y, w, h) = faces[0]
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.equalizeHist(roi_gray)
            
            cv2.imwrite(filepath, roi_gray)
            
            # Salva no Banco de Dados JSON (NoSQL)
            db = get_db()
            label_id = len(db['users']) + 1
            
            db['users'].append({
                'label_id': label_id,
                'name': name,
                'image_path': filepath.replace('\\', '/')
            })
            save_db(db)
            
            # Recarrega a memória e treina o modelo novamente
            load_known_faces()
            
            return jsonify({'success': f'Usuário {name} cadastrado com sucesso!'}), 200
            
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': f'Erro interno: {str(e)}'}), 500

if __name__ == '__main__':
    print("Iniciando Servidor Flask de Reconhecimento Facial...")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
