import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'

const prefix = path.resolve('output/runs/dataset-split-web-20261128')
const base = 'http://127.0.0.1:54428'
const debug = 'http://127.0.0.1:54479'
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
  await mkdir(path.join(prefix, 'browser-upload'), { recursive: true })
  start('python', ['-X','utf8','-B','-c',
    'from pathlib import Path; from backend import config; config.DATABASE_URI="sqlite:///:memory:"; config.UPLOAD_DIR=Path("output/runs/dataset-split-web-20261128/browser-upload"); from backend.app import app; app.run(host="127.0.0.1", port=54427, use_reloader=False, threaded=False)'])
  start(process.execPath, ['node_modules/vite/bin/vite.js','preview','--host','127.0.0.1','--port','54428','--strictPort'], { cwd: 'frontend', env: { ...process.env, WAYGROUND_API_TARGET: 'http://127.0.0.1:54427' } })
  await until(async () => {
    try {
      const direct = await fetch('http://127.0.0.1:54427/api/v1/health')
      const proxy = await fetch(base + '/api/v1/health')
      if (!proxy.ok || !direct.ok) diagnostics.push(`proxy=${proxy.status} direct=${direct.status}\n`)
      return proxy.ok && direct.ok
    } catch (error) { diagnostics.push(String(error.cause || error) + '\n') }
  }, 'Vite/Flask tidak siap', 12000)
  start('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
        ['--headless=new','--disable-gpu','--no-first-run','--disable-extensions','--remote-debugging-port=54479','--disable-sync','--disable-background-networking',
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
  const chooseStage = key => run("document.querySelector('nav[aria-label=\"Tahap dataset penelitian\"] a[href$=\"stage=" + key + "\"]').click()")
  const changeSelect = value => run("(() => { const field = document.querySelector('[aria-label=\"Tabel dataset penelitian\"] select'); field.value = " +
    JSON.stringify(value) + "; field.dispatchEvent(new Event('change', { bubbles: true })) })()")
  await visit('/research', '87.92%')
  await clickText('Telusuri dataset holdout')
  await until(() => has('556 ulasan sesuai filter'), 'Tautan evaluasi tidak membuka holdout')
  await clickText('Dataset & Split')
  await until(() => has('22.600 ulasan sesuai filter'), 'Tabel awal tidak tampil')
  assert.ok(await has('1 Januari 2024 hingga 30 Juni 2026 WIB'))
  assert.equal(await run("document.querySelectorAll('nav[aria-label=\"Tahap dataset penelitian\"] a').length"), 10)
  await changeSelect('DROP_LANGUAGE')
  await until(() => has('611 ulasan sesuai filter'), 'Filter bahasa tidak tampil')
  await clickText('Berikutnya')
  await until(() => has('Halaman 2 dari 31'), 'Paginasi dataset awal tidak tampil')
  await chooseStage('preprocessing')
  await until(() => has('3.116 ulasan sesuai filter'), 'Hasil preprocessing tidak tampil')
  await changeSelect('DROP_DUPLICATE_PROCESSED_TEXT')
  await until(() => has('296 ulasan sesuai filter'), 'Filter duplikat tidak tampil')
  await run("Array.from(document.querySelectorAll('summary')).find(x => x.textContent.includes('Rincian seleksi')).click()")
  assert.ok(await has('Preprocessing skripsi-v3'))
  assert.ok(await has('Cleaning setelah preprocessing'))
  await chooseStage('development')
  await until(() => has('2.216 ulasan sesuai filter'), 'Development tidak tampil')
  await screenshot('dataset-development.png')
  await chooseStage('holdout')
  await until(() => has('556 ulasan sesuai filter'), 'Holdout tidak tampil')
  await changeSelect('netral')
  await until(() => has('109 ulasan sesuai filter'), 'Filter sentimen holdout tidak tampil')
  const reviewId = await run("document.querySelector('[aria-label=\"Tabel dataset penelitian\"] tbody td div:nth-child(2)').textContent")
  await run("(() => { const field = document.querySelector('input[aria-label=\"Cari teks atau ID ulasan\"]'); " +
    "Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(field, " +
    JSON.stringify(reviewId) + "); field.dispatchEvent(new Event('input', { bubbles: true })) })()")
  await clickText('Cari')
  await until(() => has('1 ulasan sesuai filter'), 'Pencarian reviewId tidak berjalan')
  await clickText('Reset filter')
  await until(() => has('556 ulasan sesuai filter'), 'Reset filter holdout tidak berjalan')
  await screenshot('dataset-holdout.png')
  await cdp('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  await visit('/research?tab=dataset&stage=holdout', '556 ulasan sesuai filter')
  assert.ok(await run('document.documentElement.scrollWidth <= innerWidth'))
  assert.deepEqual(errors, [])
  console.log('PASS EDGE: 10 tahap, tautan holdout dari Evaluasi, filter eksklusi, paginasi, ringkasan preprocessing, split, filter sentimen, pencarian ID, dan layout seluler.')
} finally {
  if (socket?.readyState === WebSocket.OPEN) { socket.send(JSON.stringify({ id: ++messageId, method: 'Browser.close' })); await wait(350); if (socket.readyState === WebSocket.OPEN) socket.close() }
  for (const child of processes.reverse()) child.kill()
}
