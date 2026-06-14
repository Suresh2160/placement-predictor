import json

def convert_notebook(notebook_path, python_path):
    try:
        with open(notebook_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
            
        with open(python_path, 'w', encoding='utf-8') as f:
            for i, cell in enumerate(nb.get('cells', [])):
                if cell.get('cell_type') == 'code':
                    f.write(f"# --- Cell {i+1} ---\n")
                    source = ''.join(cell.get('source', []))
                    f.write(source + '\n\n')
                elif cell.get('cell_type') == 'markdown':
                    f.write(f"# --- Markdown ---\n")
                    source = ''.join(cell.get('source', []))
                    for line in source.split('\n'):
                        f.write(f"# {line}\n")
                    f.write('\n\n')
                    
        print(f"Successfully converted {notebook_path} to {python_path}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    convert_notebook('student_placement_prediction.ipynb', 'student_placement_prediction.py')
