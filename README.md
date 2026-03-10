# Sentiment-IQ 🧠📊

**Sentiment-IQ** es un sistema automatizado desarrollado en Python para la clasificación predictiva de reseñas de clientes mediante algoritmos de Machine Learning. 

Este proyecto fue diseñado aplicando estrictamente los fundamentos de la Programación Orientada a Objetos (POO), gestión eficiente de Estructuras de Datos, persistencia mediante Bases de Datos relacionales e interacción con el Sistema Operativo.

## 🚀 Tecnologías Utilizadas
* **Lenguaje:** Python 3.x
* **Machine Learning:** Scikit-Learn (CountVectorizer, MultinomialNB)
* **Base de Datos:** SQLite (Integrada)
* **Arquitectura:** Programación Orientada a Objetos (POO)

## ⚙️ Requisitos Previos e Instalación

Para ejecutar este sistema en su entorno local, es estrictamente necesario instalar la biblioteca de aprendizaje automático. Las demás bibliotecas (`os`, `sqlite3`, `threading`) son nativas de Python.

Abra su terminal y ejecute el siguiente comando para instalar las dependencias:

pip install scikit-learn

## 🖥️ Ejecución del Sistema

Una vez instalada la dependencia, ubíquese en el directorio raíz del proyecto y ejecute el archivo principal:

python main.py

El sistema inicializará la base de datos automáticamente y desplegará un menú interactivo en la consola para registrar usuarios, procesar reseñas mediante inteligencia artificial y exportar reportes analíticos.

## 📂 Estructura Principal
* `main.py`: Punto de entrada de la aplicación y gestión de la interfaz de consola.
* `gestores.py`: Contiene las clases que encapsulan la lógica de la base de datos, memoria, sistema operativo y el modelo predictivo.
* `sentiment_iq.db`: Base de datos SQLite (se genera dinámicamente en tiempo de ejecución).
* `reportes_salida/`: Directorio donde el sistema operativo exporta los resultados en formato CSV.

---
*Desarrollado por Vedany Augustin.*