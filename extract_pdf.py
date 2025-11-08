"""
Temporary script to extract text from PDF
"""
try:
    import PyPDF2
    import sys
    
    pdf_path = "VANET (1).pdf"
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for i, page in enumerate(reader.pages[:20]):  # First 20 pages
            text += f"\n--- Page {i+1} ---\n"
            text += page.extract_text()
        
        # Save to text file
        with open("pdf_content.txt", "w", encoding="utf-8") as out:
            out.write(text)
        print(f"Extracted {len(reader.pages)} pages. First 20 pages saved to pdf_content.txt")
        print("\nFirst 2000 characters:")
        print(text[:2000])
except ImportError:
    print("PyPDF2 not installed. Trying alternative...")
    try:
        import pdfplumber
        with pdfplumber.open("VANET (1).pdf") as pdf:
            text = ""
            for i, page in enumerate(pdf.pages[:20]):
                text += f"\n--- Page {i+1} ---\n"
                text += page.extract_text()
            with open("pdf_content.txt", "w", encoding="utf-8") as out:
                out.write(text)
            print("Extracted using pdfplumber")
            print("\nFirst 2000 characters:")
            print(text[:2000])
    except:
        print("Could not extract PDF. Please install PyPDF2 or pdfplumber")


