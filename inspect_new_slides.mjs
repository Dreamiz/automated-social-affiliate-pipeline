import fs from "node:fs/promises";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const deck = await PresentationFile.importPptx(
  await FileBlob.load("D:/Quan/AutomatedPipelineSystem/outputs/bao_cao_tien_do_do_an_v9.pptx"),
);
for (const index of [13, 14, 15, 16, 17, 18]) {
  const png = await deck.export({ slide: deck.slides.items[index], format: "png", scale: 1 });
  await fs.writeFile(
    `D:/Quan/AutomatedPipelineSystem/.codex-ppt-build/final-slide-${String(index + 1).padStart(2, "0")}.png`,
    new Uint8Array(await png.arrayBuffer()),
  );
}
console.log("RENDERED_NEW_SLIDES");
