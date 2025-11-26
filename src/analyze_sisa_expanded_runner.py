from analyze_sisa_composition import SISADocumentAnalyzer

def main():
    analyzer = SISADocumentAnalyzer()
    stats = analyzer.scan_sisa_dataset('data/raw/sisa_expanded')
    if stats:
        analyzer.print_report()
        analyzer.save_report('outputs/dataset_analysis/sisa_expanded_composition_report.json')

if __name__ == '__main__':
    main()
