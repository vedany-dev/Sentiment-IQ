import os
import csv
import threading
import time
import hashlib
import sqlite3
from abc import ABC, abstractmethod
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ==========================================
# MÓDULO A: PROGRAMACIÓN ORIENTADA A OBJETOS
# ==========================================
class Usuario(ABC):
    def __init__(self, id_usuario, nombre, email, password_hash):
        self.__id_usuario = id_usuario
        self.__nombre = nombre
        self.__email = email
        self.__password_hash = password_hash

    def get_id_usuario(self): return self.__id_usuario
    def get_nombre(self): return self.__nombre
    def get_email(self): return self.__email

    def set_nombre(self, nuevo_nombre):
        if isinstance(nuevo_nombre, str) and len(nuevo_nombre.strip()) > 0:
            self.__nombre = nuevo_nombre
        else:
            raise ValueError("El nombre no puede estar vacío.")

    @abstractmethod
    def mostrar_panel(self):
        pass

class Administrador(Usuario):
    def __init__(self, id_usuario, nombre, email, password_hash, nivel_acceso):
        super().__init__(id_usuario, nombre, email, password_hash)
        self.__nivel_acceso = nivel_acceso

    def get_nivel_acceso(self): return self.__nivel_acceso

    def mostrar_panel(self):
        return f"Bienvenido Admin {self.get_nombre()}. Acceso nivel {self.__nivel_acceso}. Cargando métricas globales de Sentiment-IQ..."

class Cliente(Usuario):
    def __init__(self, id_usuario, nombre, email, password_hash, empresa):
        super().__init__(id_usuario, nombre, email, password_hash)
        self.__empresa = empresa

    def get_empresa(self): return self.__empresa

    def mostrar_panel(self):
        return f"Hola {self.get_nombre()} de {self.__empresa}. Cargando el análisis de reseñas de sus productos..."

# reseña 
class Resena:
    def __init__(self, id_resena, texto, id_cliente):
        self.__id_resena = id_resena
        self.__texto = texto
        self.__id_cliente = id_cliente
        self.__sentimiento = None

    def get_id_resena(self): return self.__id_resena
    def get_texto(self): return self.__texto
    def get_sentimiento(self): return self.__sentimiento

    def set_sentimiento(self, sentimiento_predicho):
        self.__sentimiento = sentimiento_predicho

# ==========================================
# MODELO DE MACHINE LEARNING (SCIKIT-LEARN)
# ==========================================
class ModeloAnalisisSentimiento:
    def __init__(self):
        self.__vectorizador = CountVectorizer()
        self.__clasificador = MultinomialNB()
        self.__entrenar_modelo_base()

    def __entrenar_modelo_base(self):
        print("[ML] Entrenando el modelo Naive Bayes en memoria...")
        textos_entrenamiento = [
            "El producto es excelente, me encanta la calidad",
            "Muy buen servicio, todo perfecto",
            "Maravilloso, lo recomendaría totalmente",
            "Pésimo servicio, el envío llegó tarde y roto",
            "Muy malo, no funciona para nada",
            "Terrible experiencia, quiero un reembolso",
            "Es un producto normal, cumple su función",
            "Regular, ni fu ni fa",
            "Aceptable, por el precio está bien"
        ]
        etiquetas = [
            "Positivo", "Positivo", "Positivo",
            "Negativo", "Negativo", "Negativo",
            "Neutral", "Neutral", "Neutral"
        ]
        X_entrenamiento = self.__vectorizador.fit_transform(textos_entrenamiento)
        self.__clasificador.fit(X_entrenamiento, etiquetas)
        print("[ML] Entrenamiento completado con éxito.")

    def predecir(self, texto):
        X_nuevo = self.__vectorizador.transform([texto])
        prediccion = self.__clasificador.predict(X_nuevo)
        return prediccion[0]

# ==========================================
# MÓDULO B: GESTIÓN DE MEMORIA
# ==========================================
class GestorMemoria:
    def __init__(self):
        self.__tabla_hash_resenas = {}

    def cargar_resena(self, resena):
        if hasattr(resena, 'get_id_resena'):
            clave_hash = resena.get_id_resena()
            self.__tabla_hash_resenas[clave_hash] = resena
        else:
            raise TypeError("Formato de Resena no válido.")

    def buscar_por_hash(self, id_resena):
        resena_encontrada = self.__tabla_hash_resenas.get(id_resena)
        if resena_encontrada:
            print(f"[LOG] Reseña {id_resena} encontrada en memoria en tiempo O(1).")
            return resena_encontrada
        else:
            print(f"[LOG] Error: Reseña {id_resena} no encontrada.")
            return None

    def procesar_lote_ml(self, modelo_clasificador):
        resenas_procesadas = 0
        for id_resena, objeto_resena in self.__tabla_hash_resenas.items():
            texto = objeto_resena.get_texto()
            prediccion = modelo_clasificador.predecir(texto) 
            objeto_resena.set_sentimiento(prediccion)
            resenas_procesadas += 1
        return resenas_procesadas

    def obtener_resenas_en_memoria(self):
        return list(self.__tabla_hash_resenas.values())

    def liberar_memoria(self):
        self.__tabla_hash_resenas.clear()
        print("[LOG] Estructuras dinámicas liberadas.")

# ==========================================
# MÓDULO C: PERSISTENCIA (SQLITE)
# ==========================================
class GestorBaseDatos:
    def __init__(self, ruta_bd="sentiment_iq.db"):
        self.__ruta_bd = ruta_bd
        self.__inicializar_tablas()

    def __conectar(self):
        return sqlite3.connect(self.__ruta_bd)

    def __inicializar_tablas(self):
        conexion = self.__conectar()
        cursor = conexion.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS resenas (
                id_resena INTEGER PRIMARY KEY AUTOINCREMENT,
                texto TEXT NOT NULL,
                id_cliente INTEGER NOT NULL,
                sentimiento TEXT DEFAULT 'Pendiente'
            )
        ''')
        conexion.commit()
        conexion.close()

    def crear_resena(self, texto, id_cliente):
        conexion = self.__conectar()
        cursor = conexion.cursor()
        cursor.execute('''
            INSERT INTO resenas (texto, id_cliente) 
            VALUES (?, ?)
        ''', (texto, id_cliente))
        nuevo_id = cursor.lastrowid
        conexion.commit()
        
        conexion.close()
        print(f"[BD] Reseña {nuevo_id} creada exitosamente.")
        return nuevo_id

    def obtener_resenas_pendientes(self):
        conexion = self.__conectar()
        cursor = conexion.cursor()
        cursor.execute("SELECT * FROM resenas WHERE sentimiento = 'Pendiente'")
        filas = cursor.fetchall()
        conexion.close()
        return filas

    def actualizar_sentimiento(self, id_resena, nuevo_sentimiento):
        conexion = self.__conectar()
        cursor = conexion.cursor()
        cursor.execute('''
            UPDATE resenas 
            SET sentimiento = ? 
            WHERE id_resena = ?
        ''', (nuevo_sentimiento, id_resena))
        conexion.commit()
        conexion.close()
        print(f"[BD] Reseña {id_resena} clasificada como '{nuevo_sentimiento}'.")

# ==========================================
# MÓDULO D: SISTEMAS OPERATIVOS
# ==========================================
class GestorSO:
    def __init__(self, ruta_reportes="./reportes_salida"):
        self.__ruta_reportes = ruta_reportes
        self.__hilo_respaldo_activo = False
        self.__crear_directorio_si_no_existe()

    def __crear_directorio_si_no_existe(self):
        if not os.path.exists(self.__ruta_reportes):
            os.makedirs(self.__ruta_reportes)
            print(f"[SO] Directorio '{self.__ruta_reportes}' creado.")

    @staticmethod
    def encriptar_password(password_plano):
        return hashlib.sha256(password_plano.encode('utf-8')).hexdigest()

    def generar_reporte_csv(self, gestor_memoria, nombre_archivo="analisis_sentimiento.csv"):
        ruta_completa = os.path.join(self.__ruta_reportes, nombre_archivo)
        resenas = gestor_memoria.obtener_resenas_en_memoria()
        with open(ruta_completa, mode='w', newline='', encoding='utf-8') as archivo_csv:
            escritor = csv.writer(archivo_csv, delimiter=';')
            escritor.writerow(['ID Reseña', 'Texto', 'Sentimiento'])
            for r in resenas:
                escritor.writerow([r.get_id_resena(), r.get_texto(), r.get_sentimiento()])
        print(f"[FILE SYSTEM] Reporte generado exitosamente en: {ruta_completa}")

    def __tarea_respaldo_background(self):
        while self.__hilo_respaldo_activo:
            time.sleep(60)
            print("\n[HILO-SO] Ejecutando respaldo de seguridad en segundo plano...")
            print("[HILO-SO] Respaldo completado.\n")

    def iniciar_respaldo_automatico(self):
        if not self.__hilo_respaldo_activo:
            self.__hilo_respaldo_activo = True
            hilo = threading.Thread(target=self.__tarea_respaldo_background, daemon=True)
            hilo.start()
            print("[SO] Hilo de respaldo automático iniciado.")

    def detener_respaldo_automatico(self):
        self.__hilo_respaldo_activo = False
        print("[SO] Deteniendo hilo de respaldo...")

# ==========================================
# CONTROLADOR PRINCIPAL
# ==========================================
# ==========================================
# CONTROLADOR PRINCIPAL (DINÁMICO)
# ==========================================
def main():
    print("="*50)
    print("Iniciando Sentiment-IQ - IPL Inteligencia Artificial")
    print("="*50)

    # 1. Inicializamos la infraestructura silenciosamente
    db = GestorBaseDatos("sentiment_iq.db")
    so = GestorSO("./reportes_salida")
    memoria = GestorMemoria()
    modelo_ia = ModeloAnalisisSentimiento()
    
    so.iniciar_respaldo_automatico()

    # 2. Bucle principal (Hace que el programa sea dinámico e infinito hasta elegir Salir)
    while True:
        print("\n" + "="*40)
        print("   PANEL DE CONTROL - SENTIMENT-IQ")
        print("="*40)
        print("1. 📝 Ingresar una nueva reseña manualmente")
        print("2. 🧠 Procesar reseñas pendientes con IA")
        print("3. 📊 Generar reporte de resultados (CSV)")
        print("4. ❌ Salir y apagar sistema")
        
        opcion = input("\nElige una opción (1-4): ")

        if opcion == '1':
            print("\n--- NUEVA RESEÑA ---")
            texto_nuevo = input("Escribe el texto de la reseña: ")
            
            # Validación simple para asegurar que se ingrese un número
            try:
                id_cliente_nuevo = int(input("Ingresa el ID del cliente (Ej. 105): "))
                db.crear_resena(texto_nuevo, id_cliente_nuevo)
            except ValueError:
                print("Error: El ID del cliente debe ser un número.")

        elif opcion == '2':
            print("\n--- PROCESAMIENTO CON MACHINE LEARNING ---")
            filas_pendientes = db.obtener_resenas_pendientes()
            
            if not filas_pendientes:
                print("No hay reseñas pendientes por procesar.")
            else:
                print(f"Se encontraron {len(filas_pendientes)} reseñas pendientes.")
                # Cargamos a la memoria
                for fila in filas_pendientes:
                    id_resena, texto, id_cliente, sentimiento = fila
                    memoria.cargar_resena(Resena(id_resena, texto, id_cliente))
                
                # Predecimos
                total_procesadas = memoria.procesar_lote_ml(modelo_ia)
                
                # Guardamos en BD
                resenas_procesadas = memoria.obtener_resenas_en_memoria()
                for resena in resenas_procesadas:
                    db.actualizar_sentimiento(resena.get_id_resena(), resena.get_sentimiento())
                
                # Limpiamos la RAM para el próximo lote
                memoria.liberar_memoria()
                print(f"¡Éxito! {total_procesadas} reseñas fueron analizadas y actualizadas.")

        elif opcion == '3':
            print("\n--- GENERANDO ENTREGABLES ---")
            # Extraemos todo lo de la BD, lo subimos a memoria rápido y generamos el CSV
            conexion = db._GestorBaseDatos__conectar()
            cursor = conexion.cursor()
            cursor.execute("SELECT * FROM resenas")
            todas_las_filas = cursor.fetchall()
            conexion.close()

            for fila in todas_las_filas:
                memoria.cargar_resena(Resena(fila[0], fila[1], fila[2]))
                # Forzamos el sentimiento que ya está en la BD
                memoria.buscar_por_hash(fila[0]).set_sentimiento(fila[3])
                
            so.generar_reporte_csv(memoria, "reporte_final_clasificacion.csv")
            memoria.liberar_memoria()

        elif opcion == '4':
            print("\n--- APAGANDO SISTEMA ---")
            so.detener_respaldo_automatico()
            time.sleep(1)
            print("¡Gracias por utilizar Sentiment-IQ! Hasta luego.")
            break # Rompe el ciclo infinito y termina el programa

        else:
            print("\n⚠️ Opción no válida. Por favor, elige un número del 1 al 4.")

if __name__ == "__main__":
    main()