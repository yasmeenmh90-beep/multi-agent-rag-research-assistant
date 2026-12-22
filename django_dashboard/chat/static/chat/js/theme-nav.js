(() => {
  const root = document.documentElement;
  try { root.dataset.theme = localStorage.getItem('dashboard-theme') || 'dark'; } catch (_) { root.dataset.theme = 'dark'; }
  const sidebar = document.querySelector('.sidebar');
  if (!sidebar) return;
  const head = document.createElement('div'); head.className = 'mobile-nav-head';
  const menu = document.createElement('button'); menu.type = 'button'; menu.className = 'menu-toggle'; menu.setAttribute('aria-label','Toggle navigation'); menu.setAttribute('aria-expanded','false'); menu.textContent = '☰';
  menu.addEventListener('click', () => { const open = sidebar.classList.toggle('nav-open'); menu.setAttribute('aria-expanded',String(open)); });
  const theme = document.createElement('button'); theme.type='button'; theme.className='theme-toggle'; theme.setAttribute('aria-label','Toggle light and dark theme');
  const label = () => { theme.textContent = root.dataset.theme === 'light' ? '☾' : '☀'; };
  theme.addEventListener('click', () => { root.dataset.theme = root.dataset.theme === 'light' ? 'dark' : 'light'; try { localStorage.setItem('dashboard-theme',root.dataset.theme); } catch (_) {} label(); });
  label(); head.append(menu,theme); sidebar.append(head);
})();
