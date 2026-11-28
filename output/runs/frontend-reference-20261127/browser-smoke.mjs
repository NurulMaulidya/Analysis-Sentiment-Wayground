import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'

const prefix = path.resolve('output/runs/frontend-reference-20261127')
const base = 'http://127.0.0.1:54218'
const debug = 'http://127.0.0.1:54269'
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
  await writeFile(fixture, 'content,label\nAplikasi bagus dan mudah digunakan,positif\nError ketika login,negatif\nAplikasi bagus dan mudah digunakan,positif\n')
  start('python', ['-X','utf8','-B','-c',
    'from pathlib import Path; from backend import config; config.DATABASE_URI="sqlite:///:memory:"; config.UPLOAD_DIR=Path("output/runs/frontend-reference-20261127/browser-upload"); from backend.app import app; app.run(host="127.0.0.1", port=54217, use_reloader=False, threaded=False)'])
  start(process.execPath, ['node_modules/vite/bin/vite.js','preview','--host','127.0.0.1','--port','54218','--strictPort'], { cwd: 'frontend', env: { ...process.env, WAYGROUND_API_TARGET: 'http://127.0.0.1:54217' } })
  await until(async () => {
    try {
      const direct = await fetch('http://127.0.0.1:54217/api/v1/health')
      const proxy = await fetch(base + '/api/v1/health')
      if (!proxy.ok || !direct.ok) diagnostics.push(`proxy=${proxy.status} direct=${direct.status}\n`)
      return proxy.ok && direct.ok
    } catch (error) { diagnostics.push(String(error.cause || error) + '\n') }
  }, 'Vite/Flask tidak siap', 12000)
  start('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
        ['--headless=new','--disable-gpu','--no-first-run','--disable-extensions','--remote-debugging-port=54269','--disable-sync','--disable-background-networking',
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
  assert.equal(await run("getComputedStyle(document.querySelector('.app-sidebar')).backgroundColor"), 'rgb(68, 27, 68)')
  assert.ok(await run("document.querySelector('img[src*=\"wayground-logo\"]').naturalWidth > 0"))
  await screenshot('dashboard-desktop.png')
  await visit('/research', '87.92%')
  await clickText('Tujuh Eksperimen')
  await until(() => has('Ambang Netral 0'), 'Eksperimen threshold tidak terlihat')
  await visit('/predict-new', 'Prediksi Satu Ulasan')
  await run(`(() => {
    const field = document.querySelector('textarea')
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(field, 'Kuisnya seru dan mudah digunakan')
    field.dispatchEvent(new Event('input', { bubbles: true }))
  })()`)
  await clickText('Analisis')
  await until(() => has('Lihat Proses'), 'Prediksi tidak muncul')
  await clickText('Lihat Proses')
  await until(() => has('Pembobotan TF-IDF'), 'Detail prediksi tidak muncul')
  await visit('/history?tab=single', 'Kuisnya seru dan mudah digunakan')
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
  await visit('/analysis/' + id + '/tfidf', 'Vocabulary aktual')
  await visit('/analysis/' + id + '/results/aspects', 'Hasil aspek setiap ulasan')
  await visit('/analysis/' + id + '/results/evaluation', 'Confusion matrix')
  await cdp('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  await visit('/', 'Distribusi label dataset')
  assert.ok(await run('document.documentElement.scrollWidth <= innerWidth'))
  await screenshot('dashboard-mobile.png')
  assert.deepEqual(errors, [])
  console.log('PASS EDGE: dashboard desktop/mobil, halaman penelitian, prediksi dan riwayat, upload, TF-IDF, aspek, confusion matrix.')
} finally {
  if (socket?.readyState === WebSocket.OPEN) { socket.send(JSON.stringify({ id: ++messageId, method: 'Browser.close' })); await wait(350); if (socket.readyState === WebSocket.OPEN) socket.close() }
  for (const child of processes.reverse()) child.kill()
}
