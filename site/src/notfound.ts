// Show which address was requested (as text, never as markup).
const target = document.querySelector<HTMLElement>("[data-path]");
if (target) target.textContent = decodeURI(location.pathname + location.search);
