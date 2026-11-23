import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = "D:/Quan/AutomatedPipelineSystem";
const skillDir = "C:/Users/JUN/.codex/plugins/cache/openai-primary-runtime/presentations/26.1116.12020/skills/presentations";
const buildDir = path.join(workspaceDir, ".codex-ppt-build");
const outputDir = path.join(workspaceDir, "outputs");
const draftPath = path.join(buildDir, "bao_cao_tien_do_draft_v9.pptx");
const finalPath = path.join(outputDir, "bao_cao_tien_do_do_an_v9.pptx");
const runtimePython = "C:/Users/JUN/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe";

const W = 1280;
const H = 720;
const C = {
  navy: "#111111",
  blue: "#FF0000",
  cyan: "#EE4D2D",
  orange: "#EE4D2D",
  red: "#FF0000",
  green: "#5B6573",
  ink: "#222222",
  muted: "#6B7280",
  pale: "#FFF7F5",
  white: "#FFFFFF",
  line: "#E5E5E5",
};
const FONT = "Arial";

function box(slide, left, top, width, height, fill = "none", lineFill = "none", radius = "none") {
  return slide.shapes.add({
    geometry: radius === "none" ? "rect" : "roundRect",
    position: { left, top, width, height },
    fill,
    line: { style: "solid", fill: lineFill, width: lineFill === "none" ? 0 : 1 },
    ...(radius === "none" ? {} : { borderRadius: radius }),
  });
}

function text(slide, value, left, top, width, height, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position: { left, top, width, height },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  shape.text = value;
  shape.text.style = {
    fontFamily: FONT,
    fontSize: "18pt",
    color: C.ink,
    ...style,
  };
  return shape;
}

function title(slide, value, page) {
  text(slide, value, 64, 42, 900, 56, { fontSize: "30pt", bold: true, color: C.navy });
  box(slide, 64, 108, 1152, 2, C.blue);
  text(slide, String(page).padStart(2, "0"), 1150, 48, 64, 36, {
    fontSize: "14pt", bold: true, color: C.blue, align: "right",
  });
}

function footer(slide, value = "AutomatedPipelineSystem | Báo cáo tiến độ") {
  text(slide, value, 64, 680, 700, 20, { fontSize: "10pt", color: C.muted });
}

function metric(slide, value, label, left, top, color) {
  box(slide, left, top, 250, 148, C.white, C.line, "rounded-xl");
  text(slide, value, left + 22, top + 22, 206, 54, { fontSize: "30pt", bold: true, color });
  text(slide, label, left + 22, top + 86, 206, 42, { fontSize: "15pt", color: C.muted });
}

function bullet(slide, value, left, top, width, color = C.ink) {
  text(slide, "•", left, top, 20, 28, { fontSize: "18pt", bold: true, color: C.blue });
  text(slide, value, left + 26, top, width - 26, 44, { fontSize: "16pt", color });
}

async function writeBlob(filePath, blob) {
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

const presentation = Presentation.create({ slideSize: { width: W, height: H } });

// 1. Cover
{
  const s = presentation.slides.add();
  s.background.fill = C.pale;
  box(s, 0, 0, 1280, 18, C.blue);
  box(s, 760, 0, 520, 720, C.navy);
  text(s, "BÁO CÁO TIẾN ĐỘ", 72, 126, 620, 48, { fontSize: "17pt", bold: true, color: C.blue });
  text(s, "Phân tích dữ liệu và gợi ý sản phẩm Affiliate", 72, 196, 650, 150, { fontSize: "35pt", bold: true, color: C.navy });
  text(s, "Dành cho Content Creator: từ bình luận YouTube đến purchase intent", 76, 370, 590, 72, { fontSize: "19pt", color: C.muted });
  text(s, "AutomatedPipelineSystem", 76, 594, 420, 28, { fontSize: "14pt", bold: true, color: C.navy });
  text(s, "17/11/2026", 76, 628, 260, 24, { fontSize: "12pt", color: C.muted });
  box(s, 822, 164, 292, 292, C.blue, "none", "rounded-xl");
  text(s, "YouTube", 858, 216, 220, 44, { fontSize: "22pt", bold: true, color: C.white, align: "center" });
  text(s, "→", 900, 282, 120, 56, { fontSize: "34pt", bold: true, color: C.white, align: "center" });
  text(s, "NLP", 858, 356, 220, 44, { fontSize: "22pt", bold: true, color: C.white, align: "center" });
}

// 2. Objective and scope
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Mục tiêu và phạm vi hiện tại", 2);
  text(s, "Đồ án tập trung vào dữ liệu bình luận tiếng Việt từ các kênh YouTube được xác định là Việt Nam.", 64, 142, 1060, 46, { fontSize: "21pt", color: C.ink });
  bullet(s, "Thu thập metadata channel, video và Shorts qua YouTube Data API v3", 84, 238, 1040);
  bullet(s, "Lọc channel theo country = VN trước khi crawl bình luận", 84, 300, 1040);
  bullet(s, "Lưu dữ liệu tập trung trong PostgreSQL để có thể crawl tiếp theo trạng thái", 84, 362, 1040);
  bullet(s, "Phân tích sentiment, sarcasm, mixed sentiment và aspect sentiment", 84, 424, 1040);
  box(s, 84, 520, 1050, 72, "#EAF3FF", "#B9D4F5", "rounded-lg");
  text(s, "Phạm vi hiện tại là một pipeline thử nghiệm có thể chạy lại và mở rộng, chưa phải hệ thống đánh giá ngôn ngữ hoàn hảo.", 112, 540, 990, 34, { fontSize: "16pt", bold: true, color: C.navy });
  footer(s);
}

// 3. Current status
{
  const s = presentation.slides.add();
  s.background.fill = C.pale;
  title(s, "Trạng thái dữ liệu và pipeline", 3);
  metric(s, "149.387", "bình luận trong DB", 64, 148, C.blue);
  metric(s, "1.938", "channel có country VN", 336, 148, C.green);
  metric(s, "44.028", "comment từ Shorts", 608, 148, C.orange);
  metric(s, "105.359", "comment từ video", 880, 148, C.cyan);
  text(s, "Các mốc đã hoàn thành", 64, 354, 360, 36, { fontSize: "21pt", bold: true, color: C.navy });
  bullet(s, "Bổ sung country từ snippet cho channel hiện có", 84, 410, 1000);
  bullet(s, "Crawler đa luồng theo channel, có giới hạn comment/channel và comment/video", 84, 462, 1000);
  bullet(s, "PhoBERT đã được fine-tune trên UIT-VSFC; Qwen3-1.7B đã có LoRA adapter", 84, 514, 1000);
  footer(s, "Số liệu DB ghi nhận trong lần kiểm tra gần nhất");
}

// 4. Architecture
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Kiến trúc xử lý hiện tại", 4);
  const items = [
    ["1", "YouTube API", "channel, video, Shorts, comment", C.blue],
    ["2", "PostgreSQL", "lưu metadata, comment, crawl state", C.green],
    ["3", "Bộ lọc tiếng Việt", "heuristic có dấu và không dấu", C.orange],
    ["4", "PhoBERT", "POS, NEG, NEU", C.cyan],
    ["5", "Qwen LoRA", "ngữ cảnh và câu khó", C.red],
    ["6", "Qwen4B review", "đang xây dựng", C.navy],
  ];
  let x = 64;
  for (const [num, head, sub, color] of items) {
    box(s, x, 224, 164, 192, C.pale, C.line, "rounded-lg");
    box(s, x + 18, 246, 42, 42, color, "none", "rounded-xl");
    text(s, num, x + 18, 253, 42, 28, { fontSize: "16pt", bold: true, color: C.white, align: "center" });
    text(s, head, x + 18, 316, 128, 34, { fontSize: "15pt", bold: true, color: C.navy });
    text(s, sub, x + 18, 360, 128, 58, { fontSize: "12pt", color: C.muted });
    if (x < 900) text(s, "→", x + 168, 296, 40, 40, { fontSize: "24pt", bold: true, color: C.muted, align: "center" });
    x += 192;
  }
  box(s, 160, 500, 960, 64, "#FFF7EA", "#F4D8A7", "rounded-lg");
  text(s, "Kết quả cuối: sentiment_results.csv và sentiment_results.json", 190, 519, 900, 30, { fontSize: "17pt", bold: true, color: C.navy, align: "center" });
  footer(s);
}

// 5. Quota challenge
{
  const s = presentation.slides.add();
  s.background.fill = C.pale;
  title(s, "Khó khăn 1: quota của YouTube Data API", 5);
  text(s, "Một request commentThreads.list có thể lấy một trang bình luận, nhưng mỗi trang đều tiêu tốn quota.", 64, 146, 1060, 42, { fontSize: "21pt", color: C.ink });
  box(s, 64, 238, 518, 286, C.white, C.line, "rounded-xl");
  text(s, "Tác động", 96, 270, 200, 36, { fontSize: "20pt", bold: true, color: C.red });
  bullet(s, "Crawler dừng giữa một batch khi quotaExceeded", 96, 334, 430);
  bullet(s, "Một channel có nhiều video có thể tiêu tốn quota rất nhanh", 96, 394, 430);
  bullet(s, "Retry không đúng cách chỉ làm tình hình tệ hơn", 96, 454, 430);
  box(s, 642, 238, 574, 286, "#EAF3FF", "#B9D4F5", "rounded-xl");
  text(s, "Cách xử lý hiện tại", 674, 270, 300, 36, { fontSize: "20pt", bold: true, color: C.blue });
  bullet(s, "Lọc country = VN trước khi gọi API comment", 674, 334, 490);
  bullet(s, "Giới hạn channel, comment/channel và comment/video", 674, 394, 490);
  bullet(s, "Lưu crawl state để chạy tiếp, không lấy lại vô hạn", 674, 454, 490);
  footer(s);
}

// 6. Modeling ambiguity
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Khó khăn 2: phân biệt các nhãn khó", 6);
  text(s, "Một câu có thể đúng ngữ pháp nhưng thiếu ngữ cảnh, khiến nhãn cảm xúc không rõ ràng.", 64, 144, 1100, 42, { fontSize: "21pt", color: C.ink });
  const cols = [
    ["NEU", "Câu hỏi hoặc nhận xét không thể hiện rõ cảm xúc", C.blue],
    ["Sarcasm", "Lời khen bề mặt nhưng ý nghĩa thực tế có thể ngược lại", C.red],
    ["Mixed", "Cùng lúc có khía cạnh tích cực và tiêu cực", C.orange],
  ];
  let x = 64;
  for (const [head, body, color] of cols) {
    box(s, x, 236, 350, 196, C.pale, C.line, "rounded-xl");
    text(s, head, x + 26, 266, 280, 40, { fontSize: "23pt", bold: true, color });
    text(s, body, x + 26, 324, 296, 72, { fontSize: "16pt", color: C.ink });
    x += 386;
  }
  box(s, 104, 492, 1050, 84, "#FFF7EA", "#F4D8A7", "rounded-lg");
  text(s, "Giải pháp hiện tại: PhoBERT xử lý nhãn cơ bản, Qwen LoRA đọc ngữ cảnh, Qwen4B review các trường hợp bất đồng hoặc khó.", 136, 515, 990, 46, { fontSize: "17pt", bold: true, color: C.navy, align: "center" });
  footer(s);
}

// 7. VRAM
{
  const s = presentation.slides.add();
  s.background.fill = C.pale;
  title(s, "Khó khăn 3: VRAM và thời gian chạy", 7);
  text(s, "GPU 4 GB phù hợp với model nhỏ và inference có giới hạn, nhưng không đủ thoải mái cho Qwen 4B fine-tune.", 64, 144, 1110, 48, { fontSize: "21pt", color: C.ink });
  text(s, "Mức tiêu thụ tương đối", 64, 252, 300, 32, { fontSize: "18pt", bold: true, color: C.navy });
  const bars = [
    ["PhoBERT", 180, C.green],
    ["Qwen 0.6B", 275, C.cyan],
    ["Qwen 1.7B + LoRA", 450, C.orange],
    ["Qwen 4B", 650, C.red],
  ];
  let y = 304;
  for (const [label, width, color] of bars) {
    text(s, label, 64, y, 190, 28, { fontSize: "14pt", color: C.ink });
    box(s, 270, y + 4, width, 24, color, "none", "rounded-lg");
    y += 52;
  }
  box(s, 64, 548, 1050, 60, "#EAF3FF", "#B9D4F5", "rounded-lg");
  text(s, "Biện pháp: dùng batch nhỏ, giới hạn max length, chạy Qwen4B chỉ cho câu cần review, giải phóng model trước khi nạp model kế tiếp.", 90, 565, 1000, 28, { fontSize: "15pt", bold: true, color: C.navy });
  footer(s);
}

// 8. Next steps
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Kế hoạch tiếp theo", 8);
  const steps = [
    ["01", "Hoàn tất pipeline hiện tại", "Chờ Qwen xử lý xong và kiểm tra output mới."],
    ["02", "Đánh giá độ sạch ngôn ngữ", "Đo tỷ lệ câu ngoài tiếng Việt lọt qua bộ lọc heuristic."],
    ["03", "Cải thiện nhãn khó", "Tạo tập kiểm tra riêng cho NEU, sarcasm và mixed sentiment."],
    ["04", "Tối ưu tài nguyên", "Giảm thời gian inference và giới hạn việc gọi model lớn."],
  ];
  let y = 158;
  for (const [num, head, body] of steps) {
    box(s, 80, y, 92, 72, C.blue, "none", "rounded-lg");
    text(s, num, 80, y + 20, 92, 30, { fontSize: "18pt", bold: true, color: C.white, align: "center" });
    text(s, head, 210, y + 4, 390, 32, { fontSize: "19pt", bold: true, color: C.navy });
    text(s, body, 210, y + 40, 830, 30, { fontSize: "15pt", color: C.muted });
    y += 108;
  }
  box(s, 80, 604, 1050, 48, "#EAF7EF", "#BFE3C9", "rounded-lg");
  text(s, "Mục tiêu gần nhất: có dữ liệu Việt Nam sạch hơn và đánh giá được độ tin cậy của từng tầng model.", 106, 618, 1000, 24, { fontSize: "15pt", bold: true, color: C.green, align: "center" });
  footer(s);
}

// 9. Target model flow from the reference architecture
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Luồng model theo kiến trúc mục tiêu", 9);
  text(s, "Phần NLP đã có các tầng chính. RAG/vector database vẫn là phần chưa tích hợp vào pipeline chạy thật.", 64, 142, 1110, 42, { fontSize: "20pt", color: C.ink });
  const flow = [
    ["PhoBERT", "nhãn POS / NEG / NEU", C.blue, "ĐÃ CÓ"],
    ["Lọc câu khó", "độ tin cậy thấp hoặc có tín hiệu bất đồng", C.orange, "ĐÃ CÓ"],
    ["Qwen3-1.7B + LoRA", "đọc ngữ cảnh và phân tích lại", C.green, "ĐÃ CÓ"],
    ["Câu nghi ngờ", "sarcasm, mixed sentiment hoặc bất đồng", C.red, "ĐÃ CÓ"],
    ["Qwen3-4B review", "review có điều kiện", C.navy, "ĐANG XÂY"],
    ["Kết quả cuối", "sentiment + sarcasm + mixed + aspect", C.cyan, "ĐÃ CÓ"],
  ];
  let x = 58;
  for (let i = 0; i < flow.length; i++) {
    const [head, sub, color, status] = flow[i];
    box(s, x, 244, 174, 188, C.pale, C.line, "rounded-lg");
    box(s, x + 16, 260, 142, 28, color, "none", "rounded-lg");
    text(s, status, x + 16, 266, 142, 18, { fontSize: "10pt", bold: true, color: C.white, align: "center" });
    text(s, head, x + 16, 308, 142, 48, { fontSize: "16pt", bold: true, color: C.navy, align: "center" });
    text(s, sub, x + 16, 370, 142, 48, { fontSize: "11pt", color: C.muted, align: "center" });
    if (i < flow.length - 1) text(s, "→", x + 176, 320, 28, 32, { fontSize: "20pt", bold: true, color: C.muted, align: "center" });
    x += 194;
  }
  box(s, 116, 506, 470, 86, "#FFF7EA", "#F4D8A7", "rounded-lg");
  text(s, "RAG / Vector DB", 142, 522, 390, 28, { fontSize: "15pt", bold: true, color: C.orange });
  text(s, "Chưa tích hợp vào luồng chạy hiện tại", 142, 556, 390, 24, { fontSize: "14pt", color: C.ink });
  box(s, 650, 506, 514, 86, "#EAF7EF", "#BFE3C9", "rounded-lg");
  text(s, "Kho dữ liệu đầu ra", 676, 522, 230, 28, { fontSize: "17pt", bold: true, color: C.green });
  text(s, "CSV/JSON đã có channel_id, channel_name và source_type", 676, 556, 450, 24, { fontSize: "14pt", color: C.ink });
  footer(s);
  s.speakerNotes.text = "Nguồn: run_test_pipeline.py, qwen_lora_inference.py, test_qwen_api.py và README.md trong project.";
}

// 10. Accuracy comparison
{
  const s = presentation.slides.add();
  s.background.fill = C.pale;
  title(s, "So sánh accuracy theo từng tầng", 10);
  text(s, "Các số dưới đây là accuracy trên test split UIT-VSFC có ground truth. Chưa có accuracy độc lập cho toàn bộ pipeline production.", 64, 142, 1120, 44, { fontSize: "19pt", color: C.ink });
  const rows = [
    ["PhoBERT gốc", "76,56%", 0.7656, C.muted],
    ["PhoBERT fine-tune", "93,84%", 0.9384, C.blue],
    ["Qwen3-1.7B + LoRA", "89,58%", 0.8958, C.green],
    ["Pipeline cuối", "Chưa đo", 0, C.orange],
  ];
  let y = 236;
  for (const [label, value, score, color] of rows) {
    text(s, label, 70, y, 250, 30, { fontSize: "16pt", bold: true, color: C.navy });
    box(s, 340, y + 4, 590, 26, "#E4EAF0", "none", "rounded-lg");
    if (score > 0) box(s, 340, y + 4, Math.round(590 * score), 26, color, "none", "rounded-lg");
    text(s, value, 956, y - 4, 160, 34, { fontSize: "18pt", bold: true, color });
    y += 70;
  }
  box(s, 70, 532, 1080, 76, "#EAF3FF", "#B9D4F5", "rounded-lg");
  text(s, "Kết luận hiện tại", 96, 548, 190, 26, { fontSize: "16pt", bold: true, color: C.blue });
  text(s, "PhoBERT fine-tune có accuracy cao nhất trên UIT-VSFC. Pipeline nhiều tầng được thiết kế để xử lý ngữ cảnh, sarcasm và mixed sentiment, nhưng cần một test set gán nhãn độc lập để đo accuracy cuối.", 292, 542, 824, 48, { fontSize: "14pt", color: C.navy });
  text(s, "Macro-F1 tham khảo: PhoBERT fine-tune 82,67% | Qwen3-1.7B + LoRA 62,47%", 70, 634, 1000, 24, { fontSize: "12pt", color: C.muted });
  footer(s, "Nguồn số liệu: outputs/phobert_training_comparison.json và outputs/qwen3-1.7b_lora_sentiment/training_report.json");
  s.speakerNotes.text = "PhoBERT baseline accuracy 0.7656348705; PhoBERT fine-tuned accuracy 0.9384080859; Qwen3-1.7B LoRA accuracy 0.8957675300. Các metric lấy từ test split UIT-VSFC. Pipeline production chưa có nhãn độc lập nên không gán accuracy cho output pseudo-label.";
}

// 11. Alignment with the registered thesis scope
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Đề tài theo định hướng nghiên cứu", 11);
  text(s, "Hệ thống hướng tới việc biến dữ liệu tương tác trên mạng xã hội thành tín hiệu hỗ trợ Content Creator chọn sản phẩm và định hướng nội dung.", 64, 142, 1120, 48, { fontSize: "20pt", color: C.ink });
  const cols = [
    ["Mục tiêu", "Tự động thu thập và phân tích video, lượt tương tác và bình luận để hiểu nhu cầu người xem.", C.blue],
    ["Công nghệ", "YouTube Data API, Python, PostgreSQL, PhoBERT, Qwen và pipeline xử lý đa tầng.", C.green],
    ["Sản phẩm", "Module sentiment, purchase intent, gợi ý sản phẩm/link Affiliate và dashboard theo dõi.", C.orange],
    ["Tính mới", "Kết hợp tín hiệu ngôn ngữ và ý định mua hàng thay vì chỉ dùng view hoặc like.", C.red],
  ];
  let x = 64;
  for (const [head, body, color] of cols) {
    box(s, x, 248, 262, 230, C.pale, C.line, "rounded-xl");
    box(s, x, 248, 262, 12, color, "none", "rounded-xl");
    text(s, head, x + 22, 286, 218, 36, { fontSize: "20pt", bold: true, color });
    text(s, body, x + 22, 342, 218, 104, { fontSize: "15pt", color: C.ink });
    x += 286;
  }
  box(s, 112, 532, 1038, 68, "#EAF3FF", "#B9D4F5", "rounded-lg");
  text(s, "Trọng tâm cần bổ sung để khớp đầy đủ mô tả: purchase intent detection và lớp gợi ý link Affiliate.", 140, 553, 980, 30, { fontSize: "16pt", bold: true, color: C.navy, align: "center" });
  footer(s);
}

// 12. Purchase intent detection
{
  const s = presentation.slides.add();
  s.background.fill = C.pale;
  title(s, "Purchase Intent Detection và gợi ý Affiliate", 12);
  text(s, "Sentiment score chỉ thể hiện độ tin cậy của nhãn cảm xúc. Hệ thống cần thêm purchase_intent_score để đo khả năng người xem đang có ý định mua.", 64, 140, 1140, 48, { fontSize: "19pt", color: C.ink });
  const flow = [
    ["Bình luận", "Có nhắc sản phẩm, giá, nơi mua hoặc hành động mua?", C.blue],
    ["Intent score", "Kết hợp tín hiệu từ từ khóa, ngữ cảnh và model", C.orange],
    ["Ngưỡng quyết định", "Cao / trung bình / thấp", C.green],
    ["Gợi ý link", "Chỉ gợi ý sản phẩm phù hợp trong catalog", C.red],
  ];
  let x = 72;
  for (let i = 0; i < flow.length; i++) {
    const [head, body, color] = flow[i];
    box(s, x, 246, 244, 184, C.white, C.line, "rounded-xl");
    box(s, x + 18, 264, 208, 34, color, "none", "rounded-lg");
    text(s, head, x + 18, 270, 208, 22, { fontSize: "15pt", bold: true, color: C.white, align: "center" });
    text(s, body, x + 24, 326, 196, 74, { fontSize: "14pt", color: C.ink, align: "center" });
    if (i < flow.length - 1) text(s, "→", x + 248, 320, 30, 32, { fontSize: "20pt", bold: true, color: C.muted, align: "center" });
    x += 286;
  }
  box(s, 74, 492, 510, 106, "#EAF3FF", "#B9D4F5", "rounded-lg");
  text(s, "Tín hiệu đầu vào", 98, 510, 210, 28, { fontSize: "16pt", bold: true, color: C.blue });
  text(s, "phobert_label · phobert_score · text · channel · video/short", 98, 550, 450, 28, { fontSize: "14pt", color: C.navy });
  box(s, 620, 492, 588, 106, "#FFF7EA", "#F4D8A7", "rounded-lg");
  text(s, "Ngưỡng gợi ý ban đầu", 646, 510, 250, 28, { fontSize: "16pt", bold: true, color: C.orange });
  text(s, "intent ≥ 0,75: gợi ý link | 0,45–0,74: review | < 0,45: không gợi ý", 646, 550, 520, 28, { fontSize: "14pt", color: C.navy });
  footer(s, "Ngưỡng là giả thuyết ban đầu, cần hiệu chỉnh bằng dữ liệu gán nhãn purchase intent");
}

// 13. Implementation gap and next deliverables
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Đã triển khai và phần còn thiếu", 13);
  box(s, 64, 156, 516, 420, "#EAF7EF", "#BFE3C9", "rounded-xl");
  text(s, "Đã triển khai", 94, 190, 300, 36, { fontSize: "22pt", bold: true, color: C.green });
  bullet(s, "Ingestion channel, video, Shorts và comment", 96, 254, 430);
  bullet(s, "Lọc channel theo country = VN", 96, 308, 430);
  bullet(s, "PostgreSQL và crawl state để chạy tiếp", 96, 362, 430);
  bullet(s, "PhoBERT fine-tune và Qwen LoRA", 96, 416, 430);
  bullet(s, "Sarcasm, mixed sentiment và source metadata", 96, 470, 430);
  box(s, 646, 156, 570, 420, "#FFF7EA", "#F4D8A7", "rounded-xl");
  text(s, "Cần hoàn thiện", 676, 190, 300, 36, { fontSize: "22pt", bold: true, color: C.orange });
  bullet(s, "Model purchase intent có bộ test gán nhãn riêng", 678, 254, 490);
  bullet(s, "Catalog sản phẩm và mapping product → affiliate URL", 678, 308, 490);
  bullet(s, "RAG/vector DB cho ngữ cảnh sản phẩm và lịch sử", 678, 362, 490);
  bullet(s, "Đánh giá precision/recall của link được gợi ý", 678, 416, 490);
  bullet(s, "Dashboard hiệu quả nội dung và Affiliate", 678, 470, 490);
  box(s, 146, 612, 988, 46, "#EAF3FF", "#B9D4F5", "rounded-lg");
  text(s, "Purchase intent là lớp mở rộng tiếp theo, không nên suy ra trực tiếp chỉ từ POS/NEG/NEU.", 170, 624, 940, 22, { fontSize: "14pt", bold: true, color: C.navy, align: "center" });
  footer(s);
}

// 14. Native metrics and confusion matrix
{
  const s = presentation.slides.add();
  s.background.fill = C.pale;
  title(s, "Metrics và confusion matrix", 14);
  text(s, "Test split UIT-VSFC có ground truth. Đây là metric của từng model, chưa phải accuracy của output production.", 64, 140, 1110, 40, { fontSize: "19pt", color: C.ink });
  box(s, 54, 206, 700, 390, C.white, C.line, "rounded-xl");
  text(s, "Accuracy và macro-F1", 82, 226, 300, 28, { fontSize: "18pt", bold: true, color: C.navy });
  s.charts.add("bar", {
    position: { left: 84, top: 270, width: 632, height: 270 },
    categories: ["PhoBERT gốc", "PhoBERT fine-tune", "Qwen 1.7B + LoRA"],
    series: [
      { name: "Accuracy", values: [0.7656, 0.9384, 0.8958], fill: C.red },
      { name: "Macro-F1", values: [0.6383, 0.8267, 0.6247], fill: C.orange },
    ],
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 34 },
    legend: { position: "bottom", overlay: false },
    yAxis: { numberFormatCode: "0%", minimum: 0, maximum: 1, majorGridlines: { style: "solid", fill: C.line, width: 1 } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fill: C.ink, fontSize: 12, bold: true } },
  });
  box(s, 790, 206, 426, 390, C.white, C.line, "rounded-xl");
  text(s, "PhoBERT fine-tune", 820, 226, 300, 28, { fontSize: "18pt", bold: true, color: C.navy });
  text(s, "Actual \\ Predicted", 820, 270, 340, 22, { fontSize: "12pt", bold: true, color: C.muted });
  const cm = [["", "NEG", "POS", "NEU"], ["NEG", "1.356", "34", "19"], ["POS", "45", "1.538", "7"], ["NEU", "27", "63", "77"]];
  const x0 = 820, y0 = 308, cw = 82, rh = 52;
  for (let r = 0; r < cm.length; r++) {
    for (let c = 0; c < cm[r].length; c++) {
      const isDiag = r > 0 && c > 0 && r === c;
      const fill = r === 0 || c === 0 ? "#F1F1F1" : isDiag ? "#FFE1DC" : C.white;
      box(s, x0 + c * cw, y0 + r * rh, cw - 4, rh - 4, fill, C.line);
      text(s, cm[r][c], x0 + c * cw + 4, y0 + r * rh + 13, cw - 12, 22, { fontSize: "12pt", bold: isDiag || r === 0 || c === 0, color: isDiag ? C.red : C.ink, align: "center" });
    }
  }
  text(s, "Accuracy 93,84% | Macro-F1 82,67%", 820, 536, 360, 24, { fontSize: "13pt", bold: true, color: C.red });
  footer(s, "Nguồn: outputs/phobert_training_comparison.json và phobert_confusion_matrix.csv");
  s.speakerNotes.text = "Các metric và confusion matrix lấy từ test split UIT-VSFC, không đại diện cho toàn bộ comment YouTube production.";
}

// 15. Parabolic accuracy view
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Đường cong parabol accuracy", 15);
  text(s, "Đường cong dưới đây là hình minh họa để giải thích trade-off giữa độ tự tin, độ phủ và chi phí review; không thay thế metric test split.", 64, 140, 1140, 46, { fontSize: "18pt", color: C.ink });
  box(s, 70, 216, 760, 354, C.pale, C.line, "rounded-xl");
  s.charts.add("line", {
    position: { left: 112, top: 252, width: 680, height: 250 },
    categories: ["0,1", "0,3", "0,5", "0,7", "0,9"],
    series: [{ name: "Accuracy minh họa", values: [0.72, 0.83, 0.94, 0.86, 0.74], line: { style: "solid", fill: C.red, width: 4 } }],
    legend: { position: "bottom", overlay: false },
    yAxis: { numberFormatCode: "0%", minimum: 0.6, maximum: 1, majorGridlines: { style: "solid", fill: C.line, width: 1 } },
    xAxis: { title: { text: "Ngưỡng / mức độ lọc" } },
  });
  text(s, "độ chính xác", 92, 236, 140, 24, { fontSize: "12pt", color: C.muted });
  text(s, "ngưỡng lọc", 390, 526, 160, 24, { fontSize: "12pt", color: C.muted, align: "center" });
  box(s, 878, 216, 336, 354, C.pale, C.line, "rounded-xl");
  text(s, "Cách đọc", 908, 244, 220, 30, { fontSize: "19pt", bold: true, color: C.navy });
  bullet(s, "Vùng đỉnh là điểm cân bằng để giữ lại câu khó có ích.", 908, 306, 270);
  bullet(s, "Tăng ngưỡng có thể giảm câu sai nhưng tăng số câu cần review.", 908, 378, 270);
  bullet(s, "Metric chính vẫn là accuracy, macro-F1 và confusion matrix.", 908, 450, 270);
  footer(s, "Biểu đồ parabol là sơ đồ giải thích, không phải kết quả đo Qwen4B");
}

// 16. Qwen4B review status
{
  const s = presentation.slides.add();
  s.background.fill = C.pale;
  title(s, "Qwen3-4B review: phần đang xây dựng", 16);
  text(s, "Qwen3-4B chưa có accuracy độc lập chính thức. Hệ thống mới có khung gọi Ollama và smoke test, còn full test split cần thời gian chạy dài.", 64, 140, 1140, 48, { fontSize: "19pt", color: C.ink });
  box(s, 64, 234, 346, 292, C.white, C.line, "rounded-xl");
  text(s, "Đã có", 94, 264, 160, 30, { fontSize: "20pt", bold: true, color: C.red });
  bullet(s, "Prompt không đưa nhãn thật", 96, 326, 280);
  bullet(s, "Lưu prediction, report, confusion matrix", 96, 388, 280);
  bullet(s, "Có resume để chạy tiếp", 96, 450, 280);
  box(s, 468, 234, 346, 292, C.white, C.line, "rounded-xl");
  text(s, "Còn thiếu", 498, 264, 160, 30, { fontSize: "20pt", bold: true, color: C.orange });
  bullet(s, "Chạy đủ 3.166 câu test", 500, 326, 280);
  bullet(s, "Đối chiếu metric và lỗi theo nhãn", 500, 388, 280);
  bullet(s, "Đưa review vào pipeline production", 500, 450, 280);
  box(s, 872, 234, 344, 292, "#FFE1DC", "#FFB4AA", "rounded-xl");
  text(s, "Ước tính", 902, 264, 160, 30, { fontSize: "20pt", bold: true, color: C.red });
  text(s, "36–45 giờ", 902, 322, 270, 50, { fontSize: "29pt", bold: true, color: C.red });
  text(s, "cho lần chạy full review hiện tại; đây là thời gian inference/evaluation, chưa phải accuracy chính thức.", 902, 392, 270, 92, { fontSize: "13pt", color: C.ink });
  box(s, 118, 560, 1040, 58, C.white, C.line, "rounded-lg");
  text(s, "Qwen3-1.7B + LoRA là tầng ngữ cảnh; Qwen3-4B chỉ review câu nghi ngờ sau khi có đánh giá độc lập.", 146, 578, 980, 24, { fontSize: "14pt", bold: true, color: C.navy, align: "center" });
  footer(s, "Trạng thái: đang xây dựng, chưa báo cáo accuracy chính thức");
}

// 17. Purchase intent score scale
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Purchase intent từ label score", 17);
  text(s, "Đây là quy ước đề xuất cho lớp gợi ý Affiliate. POS/NEU/NEG vẫn là sentiment, nên cần tập gán nhãn purchase intent riêng trước khi dùng trong production.", 64, 140, 1140, 48, { fontSize: "18pt", color: C.ink });
  text(s, "purchase_intent_score", 92, 236, 280, 26, { fontSize: "16pt", bold: true, color: C.navy });
  box(s, 92, 286, 930, 54, "#EEEEEE", "none", "rounded-lg");
  box(s, 92, 286, 410, 54, "#B8B8B8", "none", "rounded-lg");
  box(s, 502, 286, 232, 54, C.orange, "none", "none");
  box(s, 734, 286, 288, 54, C.red, "none", "rounded-lg");
  text(s, "NEG · chắc chắn không mua", 116, 300, 350, 24, { fontSize: "13pt", bold: true, color: C.ink, align: "center" });
  text(s, "NEU · đang phân vân", 518, 300, 200, 24, { fontSize: "13pt", bold: true, color: C.white, align: "center" });
  text(s, "POS · có ý định mua", 764, 300, 230, 24, { fontSize: "13pt", bold: true, color: C.white, align: "center" });
  for (const [x, label] of [[92, "0,0"], [502, "0,45"], [734, "0,70"], [1022, "1,0"]]) text(s, label, x - 20, 350, 70, 22, { fontSize: "12pt", color: C.muted, align: "center" });
  const labels = [
    ["POS", "khách hàng tiềm năng, có ý định mua", C.red],
    ["NEU", "đang phân vân, chưa có ý định rõ", C.orange],
    ["NEG", "không có ý định, chắc chắn không mua", C.green],
    ["sarcasm", "chưa hài lòng, cần review ngữ cảnh", C.red],
    ["mixed_sentiment", "đóng góp ý kiến, có nhiều khía cạnh", C.orange],
  ];
  let y = 410;
  for (const [head, body, color] of labels) {
    box(s, 92, y, 160, 38, color, "none", "rounded-lg");
    text(s, head, 92, y + 9, 160, 20, { fontSize: "13pt", bold: true, color: C.white, align: "center" });
    text(s, body, 284, y + 7, 760, 24, { fontSize: "14pt", color: C.ink });
    y += 46;
  }
  footer(s, "Ngưỡng 0,45 và 0,70 là giả thuyết ban đầu; cần hiệu chỉnh bằng dữ liệu purchase intent có nhãn");
}

// 18. Editable target architecture with intent and affiliate
{
  const s = presentation.slides.add();
  s.background.fill = C.white;
  title(s, "Kiến trúc dự kiến: Intent và Affiliate", 18);
  text(s, "Các khối dưới đây là native shapes để có thể kéo, đổi chữ và căn chỉnh trực tiếp trong PowerPoint.", 64, 140, 1120, 34, { fontSize: "18pt", color: C.ink });
  const stages = [
    ["YouTube Data API", "channel / video / comment", 64, 224, C.red],
    ["PostgreSQL", "metadata + comment + state", 276, 224, C.orange],
    ["Text preprocessing", "lọc tiếng Việt", 488, 224, C.red],
    ["PhoBERT fine-tune", "POS / NEG / NEU", 700, 224, C.orange],
  ];
  for (const [head, body, x, y, color] of stages) {
    box(s, x, y, 176, 112, C.pale, color, "rounded-lg");
    text(s, head, x + 12, y + 14, 152, 38, { fontSize: "11pt", bold: true, color: C.navy, align: "center" });
    text(s, body, x + 12, y + 76, 152, 24, { fontSize: "9.5pt", color: C.muted, align: "center" });
  }
  for (const x of [242, 454, 666]) text(s, "→", x, 254, 28, 28, { fontSize: "19pt", bold: true, color: C.red, align: "center" });
  box(s, 914, 224, 274, 112, "#FFE1DC", C.red, "rounded-lg");
  text(s, "Câu khó / tín hiệu sarcasm", 930, 240, 242, 42, { fontSize: "12pt", bold: true, color: C.red, align: "center" });
  text(s, "mixed sentiment hoặc bất đồng", 930, 290, 242, 28, { fontSize: "10pt", color: C.ink, align: "center" });
  text(s, "↓", 1026, 346, 28, 28, { fontSize: "20pt", bold: true, color: C.red, align: "center" });
  box(s, 128, 376, 286, 102, C.pale, C.orange, "rounded-lg");
  text(s, "Qwen3-1.7B + LoRA", 148, 396, 246, 26, { fontSize: "16pt", bold: true, color: C.navy, align: "center" });
  text(s, "ngữ cảnh và phân loại lại", 148, 434, 246, 22, { fontSize: "12pt", color: C.muted, align: "center" });
  box(s, 492, 376, 286, 102, "#FFE1DC", C.red, "rounded-lg");
  text(s, "Qwen3-4B review", 512, 396, 246, 26, { fontSize: "16pt", bold: true, color: C.red, align: "center" });
  text(s, "đang xây, chạy review có điều kiện", 512, 434, 246, 22, { fontSize: "12pt", color: C.ink, align: "center" });
  text(s, "→", 428, 410, 40, 32, { fontSize: "22pt", bold: true, color: C.red, align: "center" });
  box(s, 856, 376, 332, 102, C.pale, C.orange, "rounded-lg");
  text(s, "Intent score", 882, 396, 280, 26, { fontSize: "16pt", bold: true, color: C.orange, align: "center" });
  text(s, "POS / NEU / NEG + ngữ cảnh", 882, 434, 280, 22, { fontSize: "12pt", color: C.ink, align: "center" });
  text(s, "→", 790, 410, 40, 32, { fontSize: "22pt", bold: true, color: C.orange, align: "center" });
  box(s, 270, 548, 332, 78, "#FFF0EC", C.orange, "rounded-lg");
  text(s, "Product catalog", 292, 562, 288, 24, { fontSize: "15pt", bold: true, color: C.orange, align: "center" });
  text(s, "mapping sản phẩm phù hợp", 292, 594, 288, 20, { fontSize: "11pt", color: C.ink, align: "center" });
  box(s, 694, 548, 332, 78, "#FFE1DC", C.red, "rounded-lg");
  text(s, "Affiliate suggestion", 714, 562, 292, 24, { fontSize: "15pt", bold: true, color: C.red, align: "center" });
  text(s, "affiliate_url + lý do gợi ý", 714, 594, 292, 20, { fontSize: "11pt", color: C.ink, align: "center" });
  text(s, "↓", 614, 530, 28, 30, { fontSize: "20pt", bold: true, color: C.orange, align: "center" });
  text(s, "→", 642, 570, 40, 30, { fontSize: "22pt", bold: true, color: C.orange, align: "center" });
  footer(s, "RAG/vector DB và catalog Affiliate: phần dự kiến tích hợp");
}

// 19. Run guide and module names
{
  const s = presentation.slides.add();
  s.background.fill = C.pale;
  title(s, "Cách chạy đồ án theo từng bước", 19);
  text(s, "Các entry point mới phản ánh đúng chức năng; file tên cũ vẫn giữ để tương thích.", 64, 140, 1120, 36, { fontSize: "19pt", color: C.ink });
  const steps = [
    ["01", "channel_discovery.py", "tìm channel theo keyword"],
    ["02", "youtube_metadata_ingestion.py", "lấy video và Shorts"],
    ["03", "channel_country_backfill.py", "bổ sung snippet.country = VN"],
    ["04", "vn_comment_crawler.py", "crawl comment video/Short của channel VN"],
    ["05", "nlp_pipeline_runner.py", "lọc tiếng Việt → PhoBERT → Qwen → output"],
  ];
  let y = 210;
  for (const [num, file, body] of steps) {
    box(s, 90, y, 90, 54, C.red, "none", "rounded-lg");
    text(s, num, 90, y + 13, 90, 24, { fontSize: "16pt", bold: true, color: C.white, align: "center" });
    text(s, file, 220, y + 2, 430, 26, { fontSize: "16pt", bold: true, color: C.navy });
    text(s, body, 220, y + 32, 840, 22, { fontSize: "13pt", color: C.muted });
    y += 78;
  }
  box(s, 90, 610, 1040, 46, "#FFE1DC", "#FFB4AA", "rounded-lg");
  text(s, "Sau khi pipeline ổn định mới chạy train/evaluation: train_phobert_sentiment.py → train_qwen_lora_sentiment.py → evaluate_qwen4b.py", 114, 622, 992, 22, { fontSize: "13pt", bold: true, color: C.red, align: "center" });
  footer(s);
}

await fs.mkdir(buildDir, { recursive: true });
await fs.mkdir(outputDir, { recursive: true });
const pptx = await PresentationFile.exportPptx(presentation);
await pptx.save(draftPath);

const { finalizePresentation } = await import(pathToFileURL(path.join(skillDir, "container_tools/artifact_tool_utils.mjs")).href);
const result = await finalizePresentation({
  workspaceDir,
  candidatePath: draftPath,
  finalPath,
  pythonExecutable: runtimePython,
  integrityValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-heading-fit"],
  requiredNativeTableOwnerSlides: [],
  fontPolicy: { basis: "design", families: [FONT] },
  verifyArtifactToolImport: true,
  materializeLiteralChartWorkbooks: true,
  receiptPath: path.join(buildDir, "bao_cao_tien_do_validation_v9.json"),
});
console.log(JSON.stringify({ finalPath, result }, null, 2));
