// Copies the paper PDF, which lives outside site/, into public/ (git-ignored there).
import fs from "node:fs";
import path from "node:path";

const root = path.resolve(import.meta.dirname, "..");
const pub = path.join(root, "public");

const pdf = path.resolve(root, "..", "paper", "report.pdf");
if (fs.existsSync(pdf)) {
  fs.copyFileSync(pdf, path.join(pub, "rl-lab-report.pdf"));
  console.log("[prepare] paper copied to public/rl-lab-report.pdf");
}
else if (process.env["CI"] || process.env["VERCEL"]) throw new Error(`missing ${pdf}: build the paper first`);
else console.warn(`[prepare] ${pdf} not found; the PDF link will 404 until the paper is built`);

