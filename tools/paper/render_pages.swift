// Render each page of a PDF to PNG with macOS PDFKit: swift tools/paper/render_pages.swift paper/main.pdf /tmp/pages
import PDFKit
import AppKit
let doc = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1]))!
let outDir = CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : "/tmp"
for i in 0..<doc.pageCount {
    let page = doc.page(at: i)!
    let r = page.bounds(for: .mediaBox); let s: CGFloat = 1.4
    let img = NSImage(size: NSSize(width: r.width * s, height: r.height * s))
    img.lockFocus(); NSColor.white.set(); NSRect(x: 0, y: 0, width: r.width * s, height: r.height * s).fill()
    let ctx = NSGraphicsContext.current!.cgContext; ctx.scaleBy(x: s, y: s); page.draw(with: .mediaBox, to: ctx); img.unlockFocus()
    let rep = NSBitmapImageRep(data: img.tiffRepresentation!)!
    try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(outDir)/page\(i+1).png"))
}
print("pages", doc.pageCount)
