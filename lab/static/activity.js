const panel = document.getElementById('live-run');
const current = document.getElementById('current');
const timeline = document.getElementById('timeline');
const source = new EventSource('/api/runs/' + panel.dataset.run + '/events');
const clock = new Intl.DateTimeFormat('ru-RU', {hour:'2-digit', minute:'2-digit', second:'2-digit'});
let last = 0;
source.onmessage = (event) => {
  const seq = Number(event.lastEventId);
  if (seq <= last) return;
  last = seq;
  const item = JSON.parse(event.data);
  const li = document.createElement('li');
  const time = document.createElement('time');
  time.dateTime = item.time;
  time.textContent = clock.format(new Date(item.time));
  const actor = document.createElement('strong');
  actor.textContent = item.actor;
  const detail = document.createElement('span');
  detail.textContent = item.message;
  if (item.details !== undefined) {
    const box = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = 'Результат вызова';
    const pre = document.createElement('pre');
    pre.style.whiteSpace = 'pre-wrap';
    pre.style.overflowWrap = 'anywhere';
    pre.textContent = JSON.stringify(item.details, null, 2);
    box.append(summary, pre);
    detail.append(box);
  }
  li.append(time, actor, detail);
  timeline.append(li);
  current.textContent = item.message;
  if (item.state !== 'running') {
    source.close();
    panel.classList.add('finished');
    if (item.state === 'done') document.getElementById('report-link').hidden = false;
    else current.classList.add('error');
  }
};
source.onerror = () => {current.textContent = 'Восстанавливаем соединение с журналом…';};
