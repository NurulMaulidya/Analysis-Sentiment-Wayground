"""
Konstanta inti penelitian Wayground.

File ini hanya menyimpan konstanta domain:
- preprocessing
- sentiment
- aspect
- path lexicon
- visualisasi

Konfigurasi eksperimen/model TIDAK disimpan di sini.
Konfigurasi final model berada di shared.final_config.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "data" / "lexicon"
MODELS_DIR = BASE_DIR / "models"

# Kamus aktif dan snapshot kamus untuk inferensi model historis.
PREPROCESSING_VERSION = "skripsi-v2"
LEGACY_VERSION = "baseline-v1"
SLANG_DICT_PATH = BASE_DIR / "data" / "slang_dict_v2.json"
NORMALIZATION_DICT_PATH = BASE_DIR / "data" / "normalization_dict_v2.json"
ACTIVE_DICTIONARY_PATHS = (SLANG_DICT_PATH, NORMALIZATION_DICT_PATH)
LEGACY_SLANG_DICT_PATH = BASE_DIR / "data" / "slang_dict.json"
LEGACY_NORMALIZATION_DICT_PATH = BASE_DIR / "data" / "normalization_dict.json"

# ============================================================================
# PARAMETER PREPROCESSING
# ============================================================================

# Bentuk inti setelah normalisasi slang pada skripsi-v2.
ACTIVE_NEGATIONS = frozenset({"tidak", "bukan", "belum", "jangan", "tak", "kurang", "tiada"})

# Daftar persis yang dipakai model historis baseline-v1.
LEGACY_NEGATION_WORDS = [
    'tidak', 'bukan', 'jangan', 'tak', 'kurang',
    'nggak', 'gak', 'ga', 'gk', 'gaks', 'nggk', 'gabisa',
    'engga', 'enggak', 'kagak', 'nda', 'ndak', 'nd',
    'napa', 'engap', 'tiada', 'stop'
]
# Nama lama dipakai kode arsip.
NEGATION_WORDS = LEGACY_NEGATION_WORDS

# Kata kunci aspek (EKSPAKSI v2.0 - Berdasarkan bahasa Indonesia gaul dan Metodologi 4.4c)
_ASPECT_KEYWORDS_BASE = {
    # ============================================================================
    # ASPEK 1: KEMUDAHAN AKSES
    # ============================================================================
    'Kemudahan Akses': [
        # === Login & Register ===
        'login', 'log-in', 'signup', 'sign-up', 'register', 'registrasi', 'akun',
        'masuk', 'keluar', 'logout', 'log-out', 'sign-out', 'signin', 'sign-in',
        'forgot password', 'lupa sandi', 'lupa kata sandi', 'reset sandi', 'ganti sandi',
        'verifikasi', 'verif', 'otp', 'email', 'surel', 'konfirmasi email',

        # === Akses & Pembukaan ===
        'buka', 'membua', 'membukakan', 'tutup', 'menutup', 'tertutup', 'menutup sendiri',
        'Aplikasi', 'app', 'aplikasi', 'aplikasinya', 'program', 'software', 'platform',
        'layar', 'layar', 'layar sentuh', 'tampilah', 'tampilkan', 'tampilan', 'tampil', 'ui', 'interface',
        'halaman', 'menu', 'beranda', 'dashboard', 'home', 'beranda', 'layanan', 'layanan', 'fitur',
        'load', 'muat', 'membaca', 'baca', 'baca', 'read',

        # === Kecepatan & Performa ===
        'lemot', 'lemot', 'lelet', 'lelet', 'lama', 'lambat', 'lamban', 'lelet',
        'cepat', 'cepet', 'cepatible', 'fast', 'quick', 'responsive', 'instant',
        'loading', 'load', 'muat', 'buffering', 'progress', 'loading', 'lemot',
        'timeout', 'wait', 'nunggu', 'tunggu', 'delay', '卡', 'pending',

        # === Koneksi & Jaringan ===
        'koneksi', 'konek', 'sinyal', 'wifi', 'data seluler', 'seluler',
        'offline', 'online', 'terhubung', 'putus', 'terputus', 'disconnect',
        'server', 'server down', 'maintenance', 'under maintenance',
        'jaringan', 'inet', 'internet', 'data', 'quota', 'kuota', 'paket data',
        'lambat', 'stabil', ' sinyal', 'sinyal',

        # === Device & Storage ===
        'hp', 'handphone', 'ponsel', 'smartphone', 'gadget', 'perangkat',
        'storage', 'penyimpanan', 'rom', 'ram', 'memori', 'memory', 'space', 'tempat',
        'install', 'download', 'update', 'uninstall', 'bersihkan', 'bersih',
        'size', 'besaran', 'size', 'kapasitas', 'memakan ruang',

        # === Umum ===
        'akses', 'aksés', 'accès', 'error', 'glitch', 'not responding',
        'crash', 'restart', 'reboot', 'refresh', 'ulang', 'ulang', 'logout', 'clear cache',
        'cache', 'setting', 'pengaturan', 'konfigurasi', 'preferences', 'preference', 'options',
        'klik', 'tap', 'tekan', 'tekan', 'send', 'kirim', 'submit',
        'input', 'form', 'formulir', 'isian', 'field', 'isian',
    ],

    # ============================================================================
    # ASPEK 2: GAMIFIKASI
    # ============================================================================
    'Gamifikasi': [
        # === Game & Play ===
        'game', 'games', 'gaming', 'main', 'mian', 'bermain', 'permainan', 'gameplay',
        'game-nya', 'gamified', 'gamifikasi', 'gamifikasi',

        # === Poin & Rewards ===
        'poin', 'poin', 'point', 'score', 'skor', 'nilai', 'skor',
        ' XP', 'experience point', 'exp', 'emas', 'koin', 'coins', 'currency', 'diamond',

        # === Ranking & Leaderboard ===
        'ranking', 'rank', 'peringkat', 'peringkat', 'naik rank', 'turun rank',
        'board', 'leaderboard', 'podium', 'top score', 'skor tertinggi',
        'highscore', 'high score', 'skor terbaik',

        # === Kompetisi & Tantangan ===
        'kompetisi', 'kompetisi', 'competition', 'turnamen', 'turnamen', 'lomba',
        'tantangan', 'challenge', 'sesi', 'sesi', 'match', 'pertandingan',
        'duel', 'versus', 'vs', 'lawannya', 'musuh', 'tekanan',
        'tanding', 'bertanding', 'score',

        # === level & Medali ===
        'level', 'tingkat', 'stage', 'fase', 'babak', 'chapter',
        'medali', 'medal', 'badge', 'lencana', 'achievement', 'tonggak', 'tonggak',

        # === Hadiah & Bonus ===
        'hadiah', 'reward', 'imbalan', 'bonus', 'streak', 'login bonus',
        'daily reward', 'hadiah harian', 'spin', 'gacha', 'lootbox', 'treasure',

        # === Motivasi & Statistik ===
        'menang', 'victory', 'kemenangan', 'victory', 'juara', 'keinginan',
        'sukses', 'selesai', 'completed', 'progress', 'kemajuan', 'kronos',

        # === Minat & Engagement ===
        'asyik', 'asyik', 'seru', 'seru', 'fun', 'hiburan', 'kebosanan', 'enjoy',

        # === Umum ===
        'streak', 'daily', 'harian', 'mingguan', 'event', 'events', 'musiman',
        'quest', 'misi', 'tugas', 'quest', 'questline', 'collect', 'koleksi', 'collectibles',
    ],

    # ============================================================================
    # ASPEK 3: MATERI/KONTEN
    # ============================================================================
    'Materi/Konten': [
        # === Soal & Quiz ===
        'soal', 'soal', 'quiz', 'kuis', 'kuis', 'question', 'pertanyaan',
        'jawaban', 'jawapan', 'jawaban', 'answer', 'options', 'pilihan',
        'pilihan ganda', 'essay', 'isian',

        # === Pembahasan & Penjelasan ===
        'pembahasan', 'bahas', 'discuss', 'penjelasan', 'explain', 'eksplorasi',
        'tutor', 'tutorial', 'panduan', 'guide', 'step', 'langkah',

        # === Materi & Topik ===
        'materi', 'pelajaran', 'bahan', 'bahan ajaran', 'kurikulum', 'silabus', 'topik',
        'bab', 'chapter', 'section', 'kategori', 'sub bab', 'subtopik',

        # === Latihan & Ujian ===
        'latihan', 'latihan', 'praktek', 'praktik', 'practice', 'try out',
        'simulasi', 'ujian', 'tes', 'test', 'evaluasi',
        'try out', 'to', 'pas', 'pas banget',

        # === Belajar & Edukasi ===
        'belajar', 'edukasi', 'education', 'sekolah', 'sekolah', 'pembelajaran',
        'ajar', 'ajarin', 'mengajar', 'ngajar', 'guru', 'tutor',

        # === Bank Soal & Sumber ===
        'bank soal', 'soal latihan', 'repository', 'koleksi', 'database',
        'resource', 'sumber belajar', 'referensi',

        # === Bahasa & Komunikasi ===
        'bahasa', 'indonesia', 'inggris', 'inggris', 'multilingual', 'terjemahan',
        'translate', 'terjemahan', 'kamus', 'dictionary', 'bilingual',

        # === Media & Visual ===
        'gambar', 'foto', 'ilustrasi', 'animasi', 'video', 'vidio', 'tutor video',
        'audio', 'suara', 'sound', 'narasi', 'naratif', 'teks', 'text',
        'font', 'huruf', 'typography',

        # === Umum ===
        'catatan', 'notes', 'bookmark', 'favorit', 'save', 'tersimpan', 'tersimpan',
        'cetak', 'print', 'download materi', 'share', 'bagikan',
    ],

    # ============================================================================
    # ASPEK 4: PERFORMA TEKNIS
    # ============================================================================
    'Performa Teknis': [
        # === Error & Bug ===
        'error', 'eror', 'error', 'error mulu', 'bug', 'bugs', 'bubo',
        'glitch', 'glitching', 'glitches', 'error 404', 'not found',
        'error message', 'error log',

        # === Crash & Force Close ===
        'crash', 'crashed', 'force close', 'forcequit', 'quit sendiri',
        'closed sendiri', 'tutup sendiri', 'tidak bisa ditutup', 'close app',
        'exit', 'quit', 'keluar sendiri', 'keluar sendiri',

        # === Lag & Performa ===
        'lag', 'lagging', 'laggy', 'fps drop', 'frame drop', 'patah', 'patah-patah',
        'lemot', 'lemot parah', 'patah-patah', 'lemot', 'lemot parah',
        'patience', 'delay', 'tertunda',

        # === Hang & Freeze ===
        'hang', 'hangs', 'hang total', 'hang parah', 'frozen', 'freeze', 'freeze',
        'not responding', 'NR', 'loading screen', 'stuck', 'mandeg', 'diam',
        'stuck', 'not moving',

        # === Network & Koneksi ===
        'network error', 'connection error', 'koneksi gagal', 'terputus',
        'timeout', 'request timeout', 'gagal load', 'gagal memuat',

        # === Update & Maintenance ===
        'maintenance', 'server down', 'server maintenance', 'server error',
        'downtime', 'offline server', 'update', 'update', 'update failed',

        # === Install & Uninstall ===
        'install gagal', 'install error', 'installation failed', 'uninstall',
        'uninstall', 'reinstall', 'clean install', 'reinstall', 'uninstall',
        'install', 'installation',

        # === Save & Data ===
        'save failed', 'gagal simpan', 'data loss', 'progress hilang', 'save error',
        'autosave', 'save data', 'save progress',

        # === Umum ===
        'notifikasi', 'notif', 'push notification', 'popup', 'ads', 'iklan',
        'pop-up', 'interstitial', 'banner',
        'restart', 'reboot', 'refresh', 'reload', 'clear cache', 'clear data',
        'log out', 'force quit', 'safe mode',
        'battery drain', 'panas', 'overheat', 'overheating', 'hp nge-hot',
        'ram usage', 'cpu usage',
    ]
}

# Kata generik ditahan sampai ada petunjuk akses, konten, atau kendala teknis.
_ASPECT_EXCLUSIONS = {
    "Kemudahan Akses": {"aplikasi", "aplikasinya", "app", "program", "fitur", "data", "options", "isian",
                       "software", "platform", "tempat", "ukuran", "update", "install", "uninstall",
                       "error", "glitch", "crash", "lemot", "lelet", "lama", "lambat", "lamban",
                       "cepat", "cepet", "delay", "restart", "reboot", "timeout", "maintenance",
                       "server down", "not responding", "terputus", "clear cache", "refresh", "progress"},
    "Gamifikasi": {"tekanan", "keinginan", "sukses", "selesai", "completed", "kemajuan", "progress",
                  "daily", "harian", "mingguan", "musiman", "tugas", "koleksi", "tingkat", "chapter"},
    "Materi/Konten": {"to", "pas", "pas banget", "options", "section", "step", "share", "bahasa", "indonesia"},
    "Performa Teknis": {"diam", "patience", "panas", "install", "installation", "update", "exit", "quit"},
}
_ASPECT_ADDITIONS = {
    "Kemudahan Akses": ("gagal masuk", "mudah masuk", "tidak bisa masuk", "mudah digunakan", "mudah pakai"),
    "Gamifikasi": ("kompetisi kuis", "papan peringkat"),
    "Materi/Konten": ("soalnya menarik", "soalnya banyak", "soalnya lengkap", "soalnya mudah", "soalnya sulit", "soalnya bagus"),
    "Performa Teknis": ("lambat muat", "loading lama", "lelet", "lambat", "pembaruan gagal", "kode error", "gagal instal"),
}
ASPECT_KEYWORDS = {
    aspect: sorted({" ".join(word.casefold().replace("-", " ").replace("_", " ").split()) for word in words} - _ASPECT_EXCLUSIONS[aspect]
                   | set(_ASPECT_ADDITIONS[aspect]))
    for aspect, words in _ASPECT_KEYWORDS_BASE.items()
}

# ============================================================================
# PARAMETER LEXICON (InSet)
# ============================================================================

# Pelabelan memuat dua lexicon. Label pakar diintegrasikan dari berkas validasi.
POSITIVE_LEXICON_PATH = DATASET_DIR / "lexicon_positive.tsv"
NEGATIVE_LEXICON_PATH = DATASET_DIR / "lexicon_negative.tsv"

# ============================================================================
# PARAMETER NEUTRAL THRESHOLD
# ============================================================================
# Ambang skor mentah untuk label awal skripsi-v2 sebelum eksperimen threshold.
# Ambang evaluasi historis tetap didefinisikan di shared.final_config.
SKRIPSI_V2_INITIAL_THRESHOLD = 0.5

# ============================================================================
# PARAMETER STOPWORD
# ============================================================================

# Stopword dasar (Sastrawi) + tambahan
# PERBAIKAN v2: Hapus kata yang memiliki makna sentimen dari stopword

# Stopword tambahan untuk penelitian ini
# CATATAN: Hapus kata sentimen dari daftar ini!
# - 'cocok' = sentimen positif untuk "suitable"
# - 'buat' = preposisi penting untuk konteks
# - 'tolong' = kata request yang penting
ADDITIONAL_STOPWORDS = [
    # Stopword dasar (kata-kata umum tanpa makna sentimen)
    'yang', 'dan', 'di', 'ke', 'dari', 'dengan', 'pada', 'adalah',
    'ini', 'itu', 'akan', 'sudah', 'ada', 'saya', 'kamu', 'anda', 'nya',
    'tersebut', 'bisa', 'hanya', 'juga', 'serta', 'atau', 'agar', 'supaya',
    'jika', 'bila', 'maka', 'sebab', 'oleh', 'sehingga',
    'tetapi', 'namun', 'meski', 'walau', 'ingin', 'hendak',
    'wajib', 'patut', 'layak',
    # Stopword tambahan (slang/chat - tidak punya makna sentimen)
    'lagi', 'dong', 'sih', 'deh', 'doang', 'dorang', 'tuh', 'mah', 'atuh', 'adja',
    'kalo', 'gitu', 'begitu', 'gtu',
    'dgn', 'gak', 'nggak', 'engga', 'si', 'gimana', 'pgn', 'pingin', 'sm',
    'tp', 'krn', 'jd', 'utk', 'pd', 'dlm', 'smua',
    'bbrp', 'beberapa', 'lm', 'lama', 'blom', 'blm', 'sdh', 'udah',
    'bkn', 'bukan', 'bsa', 'bs', 'jg', 'byk', 'brp', 'spt', 'sprti', 'nanti',
    'skrng', 'skr', 'sini', 'sitrs', 'sana', 'sndr', 'sendiri',
    'ngak', 'gt', 'dmna', 'kmn', 'kemana', 'napa', 'tpi', 'bbr', 'dll'
]

# ============================================================================
# KATA YANG DILINDUNGI PADA BASELINE-V1
# ============================================================================
# skripsi-v2 menerapkan pengecualian, termasuk menghapus "sangat" sebagai stopword.
SENTIMENT_PROTECTED_WORDS = {
    # Preposisi dengan konteks
    'untuk', 'buat',  # "cocok untuk", "bagus buat"
    # Kata request
    'tolong', 'mohon', 'diminta', 'seharusnya', 'harus',
    # Kata sentimen/kontekstual
    'cocok', 'pas', 'tepat', 'lancar', 'stabil',
    # Kata negatif yang konteksnya penting
    'parah', 'masih', 'udah', 'belum', 'mau',
    # Kata intensitas
    'banget', 'bgt', 'bangett', 'bangettt', 'sangat', 'sekali', 'abis',
}

# ============================================================================
# PARAMETER ASPECT DETECTION
# ============================================================================

# Pisahkan kalimat sambil mempertahankan tanda baca pada kutipan ulasan.
SENTENCE_DELIMITER = r"(?<=[.!?])\s+|\n+"

# ============================================================================
# PARAMETER VISUALISASI
# ============================================================================

# Warna untuk kelas sentimen
SENTIMENT_COLORS = {
    'Positif': '#22c55e',   # hijau
    'Netral': '#3b82f6',    # biru
    'Negatif': '#ef4444'    # merah
}

# Ukuran default figure
FIGURE_SIZE = (10, 6)

# ============================================================================
# PARAMETER DATASET
# ============================================================================

# Kolom dasar snapshot setelah normalisasi data hasil scraping.
EXPECTED_COLUMNS = [
    'reviewId', 'userName', 'content', 'rating', 'thumbsUpCount',
    'at', 'appVersion'
]

# ============================================================================
# KONTRAK KOLOM DATA AKHIR
# ============================================================================
# Hasil akhir tahap scraping hanya memuat empat kolom data yang relevan untuk
# tahap preprocessing, ditambah satu kunci teknis (reviewId).
#
#   tanggal    -> tanggal ulasan (dari kolom mentah at)
#   content    -> konten/ulasan (SATU-SATUNYA kolom yang diproses)
#   rating     -> rating bintang 1..5
#   appVersion -> versi aplikasi
#
# Kolom seperti userName, thumbsUpCount, replyContent, repliedAt, platform,
# packageName, language_source, scraped_at, dan kolom audit bahasa TIDAK
# diteruskan ke tahap berikutnya karena tidak dipakai di mana pun.
#
# reviewId dipertahankan sebagai kunci teknis untuk penelusuran data dan
# sebagai kunci pencocokan sekunder saat integrasi label pakar. reviewId
# BUKAN kolom data yang dianalisis.
FINAL_DATA_KEY_COLUMN = "reviewId"

FINAL_DATA_COLUMNS = [
    "tanggal",
    "content",     # konten / ulasan
    "rating",      # rating
    "appVersion",  # versi aplikasi
]

# Nama kolom sumber pada data mentah scraping.
RAW_DATE_COLUMN = "at"
RAW_CONTENT_COLUMN = "content"
RAW_RATING_COLUMN = "rating"
RAW_APP_VERSION_COLUMN = "appVersion"

# Label ramah-manusia untuk ditampilkan di laporan dan web.
FINAL_DATA_COLUMN_LABELS = {
    "tanggal": "Tanggal",
    "content": "Konten Ulasan",
    "rating": "Rating",
    "appVersion": "Versi Aplikasi",
}

# Kolom yang boleh dibawa ke tahap berikutnya (kunci teknis + 4 kolom data).
FINAL_OUTPUT_COLUMNS = [*FINAL_DATA_COLUMNS, FINAL_DATA_KEY_COLUMN]

# ============================================================================
# KELAS SENTIMEN
# ============================================================================

SENTIMENT_CLASSES = ['Positif', 'Netral', 'Negatif']

SENTIMENT_DEFINITIONS = {
    'Positif': 'Menyatakan kepuasan, pujian, manfaat yang dirasakan, atau dukungan',
    'Netral': 'Bersifat deskriptif, informatif, pertanyaan, atau saran tanpa muatan emosi',
    'Negatif': 'Menyatakan keluhan, ketidakpuasan, kekecewaan, atau kendala'
}

# ============================================================================
# ASPEK PEMBELAJARAN
# ============================================================================

ASPECTS = list(ASPECT_KEYWORDS.keys())

ASPECT_DEFINITIONS = {
    'Kemudahan Akses': 'Penilaian terhadap kemudahan akses dan kecepatan pemuatan',
    'Gamifikasi': 'Penilaian terhadap unsur permainan sebagai pendorong motivasi belajar',
    'Materi/Konten': 'Penilaian terhadap kualitas dan kelengkapan konten pembelajaran',
    'Performa Teknis': 'Penilaian terhadap stabilitas dan keandalan aplikasi'
}

ASPECT_MAPPING = {
    'Kemudahan Akses': 'Aksesibilitas dan kesiapan teknologi',
    'Gamifikasi': 'Motivasi dan keterlibatan peserta didik',
    'Materi/Konten': 'Kualitas materi dan penyampaian',
    'Performa Teknis': 'Stabilitas media pembelajaran'
}

# ============================================================================
# FUNGSI HELPER
# ============================================================================

def get_all_stopwords(base_stopwords: set[str] | None = None) -> set[str]:
    """Gabungkan stopword Sastrawi dan daftar tambahan sebelum pengecualian versi."""
    if base_stopwords is None:
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

        base_stopwords = set(StopWordRemoverFactory().get_stop_words())
    return base_stopwords | set(ADDITIONAL_STOPWORDS)

def get_aspect_keywords_for_display():
    """Format kata kunci aspek untuk tampilan."""
    result = {}
    for aspect, keywords in ASPECT_KEYWORDS.items():
        result[aspect] = {
            'keywords': keywords,
            'definition': ASPECT_DEFINITIONS.get(aspect, ''),
            'mapping': ASPECT_MAPPING.get(aspect, '')
        }
    return result

# ============================================================================
# PREPROCESSING STAGES (Untuk dokumentasi UI)
# ============================================================================
PREPROCESSING_STAGES = [
    "Cleaning",
    "Case Folding",
    "Tokenizing",
    "Normalisasi",
    "Negation Handling",
    "Stopword Removal",
    "Stemming"
]

