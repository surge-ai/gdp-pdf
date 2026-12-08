FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    file \
    jq \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-osd \
    tesseract-ocr-script-latn \
    ghostscript \
    qpdf \
    imagemagick \
    libreoffice \
    fonts-liberation \
    libgl1 \
    libglx-mesa0 \
    libglvnd0 \
    && rm -rf /var/lib/apt/lists/* \
    && fc-cache -f

RUN pip install --no-cache-dir \
    pandas==3.0.3 numpy==2.4.4 scipy==1.17.1 openpyxl==3.1.5 xlsxwriter==3.2.9 python-pptx==1.0.2 python-docx==1.2.0 lxml==6.1.0 pdfplumber==0.11.9 PyMuPDF==1.27.2.3 PyPDF2==3.0.1 pypdf==6.11.0 pdfminer.six==20251230 pdf2image==1.17.0 Pillow==12.2.0 matplotlib==3.10.9 seaborn==0.13.2 pikepdf==10.10.0 pypdfium2==5.12.1 reportlab==5.0.0 fpdf2==2.8.7 pdfrw==0.4 pytesseract==0.3.13 ocrmypdf==17.7.0 docx2txt==0.9 mammoth==1.12.0 xlrd==2.0.2 Wand==0.7.2 opencv-python-headless==5.0.0.93 imageio==2.37.4 onnxruntime==1.27.0 pyclipper==1.4.0 shapely==2.1.2 PyYAML==6.0.3 six==1.17.0 tqdm==4.69.0

RUN pip install --no-cache-dir --no-deps rapidocr-onnxruntime==1.4.4

RUN python -c "import importlib; \
    [importlib.import_module(m) for m in [ \
        'pandas', 'numpy', 'scipy', 'openpyxl', 'xlsxwriter', 'pptx', 'docx', 'lxml', \
        'pdfplumber', 'fitz', 'PyPDF2', 'pypdf', 'pdfminer', 'pdf2image', \
        'pikepdf', 'pypdfium2', 'reportlab', 'fpdf', 'pdfrw', \
        'pytesseract', 'ocrmypdf', 'rapidocr_onnxruntime', \
        'docx2txt', 'mammoth', 'xlrd', 'wand', 'cv2', 'imageio', \
        'PIL', 'matplotlib', 'seaborn']]"

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://opencode.ai/install | VERSION=1.18.14 bash \
    && /root/.opencode/bin/opencode --version
ENV PATH="/root/.opencode/bin:${PATH}"

COPY initial_workspace/ /app/
