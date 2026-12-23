"""Minimal private fixes to the existing PDT report compiler; same plots/statistics."""
from pathlib import Path


def prepare_report(root, destination):
    text=(root/'ompl/pdt/src/reports/src/base_report.cpp').read_text()
    a=text.index('  // We activate externalization')
    b=text.index('  // Now we load the used pgf libraries.',a)
    # PNG rasterization is an optional side product, not a plot/report input.
    # Removing the ImageMagick subprocess avoids a PDF security-policy failure.
    text=text[:a]+r'''  preamble << "\\tikzexternalize[prefix=tikz-externalized/]\n";

'''+text[b:]
    a=text.index('fs::path BaseReport::compileReport() const {')
    b=text.index('\nvoid BaseReport::findAndReplaceAll',a)
    text=text[:a]+r'''fs::path BaseReport::compileReport() const {
  const auto directory=fs::path(config_->get<std::string>("experiment/experimentDirectory"));
  fs::create_directories(directory/"tikz-externalized");
  const auto tex=directory/"report.tex";
  const auto pdf=directory/"report.pdf";
  for (unsigned pass=1;pass<=2;++pass) {
    const auto log=directory/("compile_pass_"+std::to_string(pass)+".log");
    const auto cmd=std::string("cd \"")+directory.string()+"\" && lualatex --interaction=nonstopmode --halt-on-error --shell-escape \""+
        tex.string()+"\" > \""+log.string()+"\" 2>&1";
    if (std::system(cmd.c_str())!=0)
      throw std::runtime_error("PDT PDF compilation failed; inspect "+log.string());
  }
  if (!fs::exists(pdf) || fs::file_size(pdf)==0)
    throw std::runtime_error("PDT compiler returned without a PDF");
  return pdf;
}
''' + text[b:]
    (destination/'pdt_base_report.cpp').write_text(text)
