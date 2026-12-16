// Show which address was requested (as text, never as markup).
import { shownAddress } from "./address.ts";

const target = document.querySelector<HTMLElement>("[data-path]");
if (target) target.textContent = shownAddress(location.pathname, location.search);
