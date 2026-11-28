import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'

const prefix = path.resolve('output/runs/visualisasi-hasil-web-20261128')
const base = 'http://127.0.0.1:54328'
const debug = 'http://127.0.0.1:54379'
const processes = []
let socket
const diagnostics = []
function start(bin, args, options = {}) {
  const child = spawn(bin, args, { windowsHide: true, ...options })
  processes.push(child)
  child.on('error', err => diagnostics.push(err.message))
  child.stderr?.on('data', chunk => diagnostics.push(chunk.toString()))
  child.stdout?.on('data', chunk => diagnostics.push(chunk.toString()))
  child.on('exit', (code, signal) => diagnostics.push(`${bin} exit ${code} ${signal || ''}\n`))
  return child
}
async function until(check, label, timeout = 25000) {
  const end = Date.now() + timeout
  do {
    try { const value = await check(); if (value) return value } catch {}
    await wait(200)
  } while (Date.now() < end)
  throw new Error(label + '\n' + diagnostics.slice(-10).join(''))
}
const pending = new Map()
const errors = []
let messageId = 0
function cdp(method, params) {
  const id = ++messageId
  socket.send(JSON.stringify({ id, method, params }))
  return new Promise((resolve, reject) => pending.set(id, { resolve, reject }))
}
async function run(js) {
  const result = await cdp('Runtime.evaluate', { expression: js, returnByValue: true, awaitPromise: true })
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.text)
  return result.result.value
}
const has = text => run('document.body.innerText.includes(' + JSON.stringify(text) + ')')
const clickText = text => run(`Array.from(document.querySelectorAll('button, a')).find(x => x.textContent.trim() === ${JSON.stringify(text)})?.click()`)
async function visit(route, expected) {
  await cdp('Page.navigate', { url: base + route })
  try {
    await until(async () => (await run('location.pathname + location.search')) === route && await has(expected),
      'halaman ' + route + ' tidak menampilkan ' + expected)
  } catch (error) {
    console.error('Browser text:', (await run('document.body.innerText')).slice(0, 1800), errors)
    throw error
  }
}
async function screenshot(name) {
  const image = await cdp('Page.captureScreenshot')
  await writeFile(path.join(prefix, name), Buffer.from(image.data, 'base64'))
}
try {
  const fixture = path.join(prefix, 'qa-sampel.csv')
  await mkdir(path.join(prefix, 'browser-upload'), { recursive: true })
  await writeFile(fixture, 'content,label\nAplikasi bagus dan mudah digunakan,netral\nError ketika login,negatif\nAplikasi bagus dan mudah digunakan,netral\n12345,netral\nzzqqxxv,netral\nKuisnya seru dan mudah digunakan,\n,negatif\n')
  start('python', ['-X','utf8','-B','-c',
    'from pathlib import Path; from backend import config; config.DATABASE_URI="sqlite:///:memory:"; config.UPLOAD_DIR=Path("output/runs/visualisasi-hasil-web-20261128/browser-upload"); from backend.app import app; app.run(host="127.0.0.1", port=54327, use_reloader=False, threaded=False)'])
  start(process.execPath, ['node_modules/vite/bin/vite.js','preview','--host','127.0.0.1','--port','54328','--strictPort'], { cwd: 'frontend', env: { ...process.env, WAYGROUND_API_TARGET: 'http://127.0.0.1:54327' } })
  await until(async () => {
    try {
      const direct = await fetch('http://127.0.0.1:54327/api/v1/health')
      const proxy = await fetch(base + '/api/v1/health')
      if (!proxy.ok || !direct.ok) diagnostics.push(`proxy=${proxy.status} direct=${direct.status}\n`)
      return proxy.ok && direct.ok
    } catch (error) { diagnostics.push(String(error.cause || error) + '\n') }
  }, 'Vite/Flask tidak siap', 12000)
  start('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
        ['--headless=new','--disable-gpu','--no-first-run','--disable-extensions','--remote-debugging-port=54379','--disable-sync','--disable-background-networking',
         '--user-data-dir=' + path.join(prefix,'browser-profile-' + process.pid + '-' + Date.now()), 'about:blank'])
  const target = await until(async () => (await (await fetch(debug + '/json/list')).json()).find(t => t.type === 'page'), 'Edge CDP tidak siap')
  socket = new WebSocket(target.webSocketDebuggerUrl)
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve); socket.addEventListener('error', reject) })
  socket.addEventListener('message', event => {
    const msg = JSON.parse(event.data)
    if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.text)
    if (msg.id) {
      const handler = pending.get(msg.id)
      if (!handler) return
      pending.delete(msg.id)
      if (msg.error) handler.reject(new Error(msg.error.message))
      else handler.resolve(msg.result)
    }
  })
  await cdp('Page.enable'); await cdp('Runtime.enable'); await cdp('DOM.enable')
  await cdp('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false })
  await visit('/', 'Distribusi label dataset')
  await clickText('Baca ulasan terkait')
  await until(() => has('154 pasangan ulasan–aspek sesuai filter'), 'Ulasan negatif Performa Teknis tidak muncul')
  assert.ok(await run("new URLSearchParams(location.search).get('aspect') === 'Performa Teknis'"))
  assert.ok(await has('Teks terkait aspek'))
  await clickText('Berikutnya')
  await until(() => has('Halaman 2 dari 8'), 'Paginasi aspek tidak berjalan')
  await screenshot('aspek-penelitian.png')
  await visit('/research', '87.92%')
  await run("document.querySelector('button[aria-label=\"Aktual Netral, prediksi Positif, 13 ulasan\"]').click()")
  await until(() => has('13 ulasan pada sel ini'), 'Ulasan hasil klik matriks tidak muncul')
  await run("document.querySelector('[aria-label=\"Ulasan dari sel terpilih\"] button').click()")
  await until(async () => await has('Pembobotan TF-IDF') && await has('Label rujukan'), 'Detail proses holdout tidak tampil')
  await screenshot('rincian-confusion-matrix.png')
  await clickText('Tutup')
  await run("document.querySelector('canvas').scrollIntoView()")
  await run(`(() => {
    const canvas = document.querySelector('canvas')
    const r = canvas.getBoundingClientRect()
    canvas.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: r.left + r.width * 170 / 500, clientY: r.top + r.height * 120 / 315 }))
  })()`)
  await until(() => has('76 ulasan pada sel ini'), 'Klik heatmap tidak memilih sel yang sesuai')
  await clickText('Diagnostik Model')
  await until(async () => await has('Kurva belajar') && await has('85.43%') && await has('13.77 pp') &&
    await has('Perbandingan OvO dan OvR'), 'Diagnostik aktif tidak tampil')
  assert.ok(await run("document.querySelector('.recharts-line-curve') !== null"))
  await run("Array.from(document.querySelectorAll('summary')).find(x => x.textContent.includes('Proyeksi PCA')).click()")
  await until(() => run("Promise.all([...document.querySelectorAll('img[src*=projections]')].map(i => fetch(i.src).then(r => r.ok))).then(v => v.length === 2 && v.every(Boolean))"), 'Gambar PCA/t-SNE gagal dimuat')
  await screenshot('diagnostik-model.png')
  await visit('/new-analysis', 'Pilih file dataset')
  const { root } = await cdp('DOM.getDocument')
  const { nodeId } = await cdp('DOM.querySelector', { nodeId: root.nodeId, selector: 'input[type=file]' })
  await cdp('DOM.setFileInputFiles', { nodeId, files: [fixture] })
  await until(() => has('Upload & Lanjutkan'), 'Pratinjau upload tidak muncul')
  await clickText('Upload & Lanjutkan')
  await until(() => run('location.pathname.endsWith("/data/original")') , 'Data upload tidak terbuka')
  const id = await run("location.pathname.split('/')[2]")
  assert.equal(id, '1', 'Sesi uji harus berasal dari basis data sementara')
  await visit('/analysis/' + id, 'Jalankan analisis lengkap')
  await clickText('Jalankan analisis lengkap')
  await until(() => run("Array.from(document.querySelectorAll('button')).some(button => button.textContent.trim() === 'Analisis ulang')"),
    'Analisis batch belum selesai')
  const coverage = await run("fetch('/api/v1/analysis/1').then(r => r.json()).then(o => o.analysis.flow)")
  assert.deepEqual([coverage.uploaded,coverage.after_dedup,coverage.predicted,coverage.evaluable], [7,5,3,2])
  assert.deepEqual([coverage.empty_source,coverage.duplicates,coverage.empty_processed,coverage.zero_vectors,coverage.predicted_without_label],[1,1,1,1,1])
  await run("document.querySelector('[aria-label=\"Cakupan unggahan\"]').scrollIntoView()")
  await screenshot('cakupan-unggahan.png')
  await visit('/analysis/' + id + '/results/aspects', 'Hasil aspek setiap ulasan')
  const aspectHref = await run("document.querySelector('figure a[href*=\"aspect=\"]').getAttribute('href')")
  await run("document.querySelector('figure a[href*=\"aspect=\"]').click()")
  await until(async () => await run("location.pathname + location.search") === aspectHref && await has('ulasan sesuai filter'),
    'Batang aspek unggahan tidak membuka filter')
  await visit('/analysis/' + id + '/results/evaluation', 'Confusion matrix')
  await run("document.querySelector('button[aria-label^=\"Aktual Netral, prediksi\"]').click()")
  await until(() => has('1 ulasan pada sel ini'), 'Ulasan evaluasi unggahan tidak muncul')
  await run("document.querySelector('[aria-label=\"Ulasan dari sel terpilih\"] button').click()")
  await until(async () => await has('Pembobotan TF-IDF') && await has('Label rujukan'), 'Detail evaluasi unggahan tidak tampil')
  await cdp('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  await visit('/research?tab=diagnostics', 'Kurva belajar')
  assert.ok(await run('document.documentElement.scrollWidth <= innerWidth'))
  await visit('/research?tab=aspects', 'pasangan ulasan–aspek sesuai filter')
  assert.ok(await run('document.documentElement.scrollWidth <= innerWidth'))
  assert.deepEqual(errors, [])
  console.log('PASS EDGE: drill-down matriks holdout dan unggahan, aspek dan paginasi, cakupan 7→5→3→2, diagnostik, dan layout seluler.')
} finally {
  if (socket?.readyState === WebSocket.OPEN) { socket.send(JSON.stringify({ id: ++messageId, method: 'Browser.close' })); await wait(350); if (socket.readyState === WebSocket.OPEN) socket.close() }
  for (const child of processes.reverse()) child.kill()
}
