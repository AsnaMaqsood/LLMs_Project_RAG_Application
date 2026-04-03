import openpyxl
import os
import re

def clean_text(text):
    """Clean text by removing extra whitespace characters."""
    if text is None:
        return ""
    text = str(text).replace('\xa0', ' ')
    if '!' in text and '=' in text:
        return ""
    return text.strip()

def get_cell_value(sheet, row_idx, col_idx):
    """Get cell value, handling merged cells properly."""
    try:
        cell = sheet.cell(row=row_idx, column=col_idx)
        
        for merged_range in sheet.merged_cells.ranges:
            try:
                if cell.coordinate in merged_range:
                    if row_idx == merged_range.min_row and col_idx == merged_range.min_col:
                        return clean_text(cell.value)
                    else:
                        return None
            except:
                # Skip invalid merged cell ranges
                continue
        
        return clean_text(cell.value)
    except:
        # Handle any cell access errors
        return ""

def is_question(text):
    """Check if text is a question."""
    if not text:
        return False
    if '?' in text:
        return True
    
    text_lower = text.lower().strip()
    
    # Check for common question starters
    # For short starters, require word boundary (space) to avoid false matches
    # e.g., "is " matches "is this" but not "issuance"
    short_question_starters = ['is ', 'are ', 'can ', 'do ', 'does ']
    if any(text_lower.startswith(q) for q in short_question_starters):
        return True
    
    long_question_starters = ['what', 'how', 'when', 'where', 'why', 'who', 'i would like']
    return any(text_lower.startswith(q + ' ') for q in long_question_starters)

def extract_product_name(sheet):
    """Extract product name from the sheet."""
    for row_idx in range(1, 5):
        for col_idx in range(1, 10):
            val = get_cell_value(sheet, row_idx, col_idx)
            if val and len(val) > 10 and 'account' in val.lower():
                return val.strip()
    return None

def extract_qa_sections(sheet):
    """Extract Q&A sections from a worksheet."""
    sections = []
    current_section = None
    
    # Detect question column
    question_col = 1
    for row_idx in range(1, min(11, sheet.max_row + 1)):
        col1 = get_cell_value(sheet, row_idx, 1)
        col2 = get_cell_value(sheet, row_idx, 2)
        
        if is_question(col2) and not is_question(col1):
            question_col = 2
            break
    
    for row_idx in range(1, sheet.max_row + 1):
        question_text = get_cell_value(sheet, row_idx, question_col)
        
        if is_question(question_text):
            if current_section:
                sections.append(current_section)
            
            current_section = {
                'question': question_text,
                'start_row': row_idx + 1,
                'end_row': row_idx,
                'question_col': question_col,
                'question_row': row_idx
            }
        elif current_section:
            has_content = any(get_cell_value(sheet, row_idx, col) for col in range(1, 21))
            if has_content:
                current_section['end_row'] = row_idx
    
    if current_section:
        sections.append(current_section)
    
    # Extract answer data
    for section in sections:
        section['answer_data'] = extract_answer_data(
            sheet, 
            section['start_row'], 
            section['end_row'], 
            section['question_row'],
            section['question_col']
        )
    
    return sections

def extract_answer_data(sheet, start_row, end_row, question_row, base_col=1):
    """Extract all data from answer area."""
    answer_data = []
    
    # Check if the question row has table headers (multiple short values in different columns)
    question_row_headers = []
    for col_idx in range(1, 21):
        val = get_cell_value(sheet, question_row, col_idx)
        if val and not is_question(val) and len(val) < 30:
            question_row_headers.append((col_idx, val))
    
    # If question row has 2+ headers, add them as the first row
    if len(question_row_headers) >= 2:
        header_row = {
            'all_values': [v for _, v in question_row_headers],
            'values_with_idx': question_row_headers,
            'row_num': question_row,
            'is_header': True
        }
        answer_data.append(header_row)
    
    for row_idx in range(start_row, end_row + 1):
        values = []
        for col_idx in range(1, 21):  # Check up to column U
            val = get_cell_value(sheet, row_idx, col_idx)
            values.append(val if val else "")
        
        row_dict = {
            'all_values': [v for v in values if v],
            'values_with_idx': [(i + 1, v) for i, v in enumerate(values) if v],
            'row_num': row_idx,
            'is_header': False
        }
        
        if row_dict['all_values']:
            answer_data.append(row_dict)
    
    return answer_data

def find_rate_sheet_section(answer_data):
    """Find rows that contain profit payment and profit rate data."""
    # Look for a row with "Profit Payment" and "Profit Rate" as standalone headers (not part of longer text)
    for idx, row in enumerate(answer_data):
        profit_payment_col = None
        profit_rate_col = None
        
        for col_idx, v in row['values_with_idx']:
            v_trimmed = str(v).strip()
            v_lower = v_trimmed.lower()
            
            # Check if this is EXACTLY "Profit Payment" or very similar (short header-like text)
            if v_lower == 'profit payment' or (v_lower.startswith('profit') and 'payment' in v_lower and len(v_trimmed) < 20):
                profit_payment_col = col_idx
            
            # Check if this is EXACTLY "Profit Rate" or very similar
            if v_lower == 'profit rate' or (v_lower.startswith('profit') and 'rate' in v_lower and len(v_trimmed) < 20):
                profit_rate_col = col_idx
        
        if profit_payment_col and profit_rate_col:
            # Found the header row - make sure these are in higher columns (not part of main answer)
            # Typically rate sheet is in columns after the main content (col > 5)
            if profit_payment_col >= 3 or profit_rate_col >= 3:
                # Get the account name from the previous row (look for "Account" keyword)
                account_name = None
                if idx > 0:
                    prev_row = answer_data[idx - 1]
                    for _, v in prev_row['values_with_idx']:
                        if 'account' in str(v).lower() and not str(v).strip().startswith(('o ', '- ', '· ')):
                            if len(v) < 50:
                                account_name = v
                                break
                
                # Determine rate sheet column range
                rate_col_start = min(profit_payment_col, profit_rate_col)
                
                #  Get data from the next row
                if idx + 1 < len(answer_data):
                    data_row = answer_data[idx + 1]
                    
                    # Extract profit payment and rate values from columns in the rate sheet range
                    profit_payment = None
                    profit_rate = None
                    
                    for col_idx, val in data_row['values_with_idx']:
                        if col_idx >= rate_col_start:
                            val_lower = str(val).lower()
                            if any(term in val_lower for term in ['semi-annually', 'quarterly', 'monthly', 'annually']):
                                profit_payment = val
                            elif any(char.isdigit() for char in str(val)):
                                try:
                                    rate_val = float(val)
                                    if rate_val < 1:
                                        rate_val *= 100
                                    profit_rate = f"{rate_val:.2f}%"
                                except:
                                    pass
                    
                    if profit_payment or profit_rate:
                        return {
                            'account_name': account_name,
                            'profit_payment': profit_payment,
                            'profit_rate': profit_rate,
                            'row_indices': [idx, idx + 1],
                            'col_indices': set(range(rate_col_start, 30))  # Exclude everything from rate_col_start onwards
                        }
    
    return None

def is_table_structure(answer_data, exclude_rows=None):
    """Check if the data represents a table."""
    if exclude_rows is None:
        exclude_rows = set()
    
    filtered_data = [row for row in answer_data if row['row_num'] not in exclude_rows]
    
    if len(filtered_data) < 3:
        return False
    
    # Check for list items
    for row in filtered_data[:3]:
        if row['all_values']:
            first_val = row['all_values'][0]
            if str(first_val).strip().startswith(('o ', '· ', '- ', '•')):
                return False
    
    # Check for consistent multi-column structure
    multi_col_rows = [row for row in filtered_data if len(row['all_values']) >= 3]
    return len(multi_col_rows) >= 3

def format_as_table(answer_data, exclude_cols=None):
    """Format data as a markdown table."""
    if not answer_data:
        return ""
    
    if exclude_cols is None:
        exclude_cols = set()
    
    # Check if first row is marked as headers
    header_row = answer_data[0]
    has_explicit_headers = header_row.get('is_header', False)
    
    # Get all column indices from all rows to determine column consistency
    all_col_indices = set()
    for row in answer_data:
        for col_idx, _ in row['values_with_idx']:
            if col_idx not in exclude_cols:
                all_col_indices.add(col_idx)
    
    # Sort column indices
    sorted_cols = sorted(all_col_indices)
    
    # For tables with many columns, limit to first 3 consistent columns
    # This handles cases like Sheet 3 where there are multiple sub-tables
    if len(sorted_cols) > 4:
        # Find the 3 most common column indices across first few rows
        col_frequency = {}
        for row in answer_data[:min(5, len(answer_data))]:
            for col_idx, _ in row ['values_with_idx']:
                if col_idx not in exclude_cols:
                    col_frequency[col_idx] = col_frequency.get(col_idx, 0) + 1
        
        # Get top 3 columns by frequency
        top_cols = sorted(col_frequency.items(), key=lambda x: (x[1], -x[0]), reverse=True)[:3]
        sorted_cols = sorted([col for col, _ in top_cols])
    
    # Build headers
    headers = []
    data_start_idx = 0
    
    if has_explicit_headers:
        # Use the explicit headers from the question row
        for idx, col_idx in enumerate(sorted_cols):
            val = next((v for c, v in header_row['values_with_idx'] if c == col_idx), "")
            # Clean up the value
            val_clean = val.strip() if val else ""
            headers.append(val_clean)
        data_start_idx = 1  # Start data from second row
        
        # Fix first column header if empty
        if headers and not headers[0]:
            headers[0] = "Feature"
    else:
        # Use first row as headers
        for col_idx in sorted_cols:
            val = next((v for c, v in header_row['values_with_idx'] if c == col_idx), "")
            # If the header value looks like a feature name rather than a header, use a generic name
            if len(val) > 30 or val.lower().startswith(('what', 'how', 'does')):
                headers.append("Feature")
            else:
                headers.append(val if val else "")
        data_start_idx = 1
    
    if not headers:
        return ""
    
    # Final check: ensure first header is not empty
    if headers[0].strip() == "":
        headers[0] = "Feature"
    
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + " --- |" * len(headers))
    
    # Add data rows
    for row in answer_data[data_start_idx:]:
        values = []
        for col_idx in sorted_cols:
            val = next((v for c, v in row['values_with_idx'] if c == col_idx), "")
            values.append(val)
        
        lines.append("| " + " | ".join(values) + " |")
    
    return '\n'.join(lines)

def format_as_list(answer_data):
    """Format data as a markdown list."""
    lines = []
    
    for row in answer_data:
        if not row['all_values']:
            continue
        
        first_val = row['all_values'][0]
        
        # Handle different list types
        if first_val.startswith('*') and 'for current account' in first_val.lower():
            lines.append("- The * applies to current accounts only")
        elif first_val.startswith(('·', 'o', '•')):
            cleaned = first_val.lstrip('·o•').strip()
            lines.append(f"- {cleaned}")
        elif re.match(r'^\d+\.', first_val):
            lines.append(f"  - {first_val}")
        elif first_val.startswith('-'):
            lines.append(f"- {first_val.lstrip('-').strip()}")
        elif first_val.lower().startswith('daily') or 'limit:' in first_val.lower():
            lines.append(f"  {first_val}")
        else:
            lines.append(f"- {first_val}")
    
    return '\n'.join(lines)

def format_answer(answer_data, product_name=None):
    """Format answer data into markdown."""
    if not answer_data:
        return ""
    
    # Check for rate sheet section
    rate_sheet = find_rate_sheet_section(answer_data)
    
    # Determine what columns to exclude
    rate_col_indices = set()
    if rate_sheet:
        rate_col_indices = rate_sheet.get('col_indices', set())
        # Also exclude adjacent columns that might be part of the rate sheet
        if rate_col_indices:
            min_rate_col = min(rate_col_indices)
            # Exclude all columns from min_rate_col onwards for rate sheet rows
            for row in answer_data:
                if row['row_num'] in [answer_data[i]['row_num'] for i in rate_sheet['row_indices'] if i < len(answer_data)]:
                    for col_idx, _ in row['values_with_idx']:
                        if col_idx >= min_rate_col:
                            rate_col_indices.add(col_idx)
    
    # Create filtered data that excludes rate sheet columns
    filtered_data = []
    exclude_rows = set()
    
    if rate_sheet:
        exclude_rows = set(answer_data[i]['row_num'] for i in rate_sheet['row_indices'] if i < len(answer_data))
    
    for row in answer_data:
        if row['row_num'] in exclude_rows:
            # For rate sheet rows, exclude rate sheet columns
            non_rate_values = [(col_idx, v) for col_idx, v in row['values_with_idx'] if col_idx not in rate_col_indices]
            if non_rate_values:
                filtered_row = {
                    'all_values': [v for _, v in non_rate_values],
                    'values_with_idx': non_rate_values,
                    'row_num': row['row_num']
                }
                filtered_data.append(filtered_row)
        else:
            # For non-rate-sheet rows, also exclude rate sheet columns
            non_rate_values = [(col_idx, v) for col_idx, v in row['values_with_idx'] if col_idx not in rate_col_indices]
            if non_rate_values:
                filtered_row = {
                    'all_values': [v for _, v in non_rate_values],
                    'values_with_idx': non_rate_values,
                    'row_num': row['row_num']
                }
                filtered_data.append(filtered_row)
    
    # Format main content
    main_content = ""
    if is_table_structure(filtered_data):
        main_content = format_as_table(filtered_data, rate_col_indices)
    else:
        main_content = format_as_list(filtered_data)
    
    # Add rate sheet section if found
    if rate_sheet:
        rate_sheet_lines = []
        
        # Create heading - just use the account name
        heading = rate_sheet['account_name'] if rate_sheet['account_name'] else product_name
        if heading:
            rate_sheet_lines.append(f"\n### {heading}\n")
        else:
            rate_sheet_lines.append(f"\n### Profit Information\n")
        
        # Check if we have profit_sections (Sheet 3 style) or regular profit_payment/rate
        if 'profit_sections' in rate_sheet and rate_sheet['profit_sections']:
            for section_text in rate_sheet['profit_sections']:
                rate_sheet_lines.append(f"- {section_text}")
        else:
            # Add profit payment and rate
            if rate_sheet['profit_payment']:
                rate_sheet_lines.append(f"- Profit Payment: {rate_sheet['profit_payment']}")
            if rate_sheet['profit_rate']:
                rate_sheet_lines.append(f"- Profit Rate: {rate_sheet['profit_rate']}")
        
        return main_content + '\n' + '\n'.join(rate_sheet_lines)
    
    return main_content

def convert_sheet_to_markdown(sheet, sheet_name, output_file):
    """Convert a single sheet to Markdown."""
    sections = extract_qa_sections(sheet)
    product_name = extract_product_name(sheet)
    
    print(f"  Sheet: {sheet_name}")
    print(f"  Product: {product_name}")
    print(f"  Found {len(sections)} Q&A sections")
    
    with open(output_file, 'w', encoding='utf-8') as md_file:
        for section in sections:
            question = section['question']
            answer_data = section['answer_data']
            
            md_file.write(f"### {question}\n\n")
            
            formatted_answer = format_answer(answer_data, product_name)
            if formatted_answer:
                md_file.write(formatted_answer + '\n\n')
            else:
                md_file.write("_No answer provided_\n\n")
    
    print(f"  [OK] Created: {output_file}")

def process_excel_file(file_path, output_dir=None):
    """Process all sheets in an Excel file and create separate MD files."""
    if not os.path.exists(file_path):
        print(f"⚠ File not found: {file_path}")
        return
    
    if output_dir is None:
        output_dir = os.path.dirname(file_path) or os.getcwd()
    
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    
    print(f"\n{'='*80}")
    print(f"Processing: {os.path.basename(file_path)}")
    print(f"{'='*80}")
    
    workbook = openpyxl.load_workbook(file_path, data_only=True)
    
    print(f"Found {len(workbook.sheetnames)} sheets: {', '.join(workbook.sheetnames)}\n")
    
    for idx, sheet_name in enumerate(workbook.sheetnames, 1):
        sheet = workbook[sheet_name]
        
        # Create output filename based on sheet name
        # Clean sheet name for filename (remove special characters)
        clean_sheet_name = re.sub(r'[^\w\s-]', '', sheet_name).strip().replace(' ', '_')
        output_file = os.path.join(output_dir, f"{base_name}_sheet{idx}_{clean_sheet_name}.md")
        
        print(f"[{idx}/{len(workbook.sheetnames)}]")
        convert_sheet_to_markdown(sheet, sheet_name, output_file)
        print()
    
    workbook.close()
    print(f"{'='*80}")
    print(f"[OK] Processing complete! Created {len(workbook.sheetnames)} markdown files")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    import sys
    
    print("\n" + "="*80)
    print("ENHANCED EXCEL TO MARKDOWN PARSER")
    print("Processes all sheets in an Excel file")
    print("="*80)
    
    if len(sys.argv) > 1:
        # Process file from command line argument
        excel_file = sys.argv[1]
        process_excel_file(excel_file)
    else:
        # Default: look for Excel files in current directory
        current_dir = os.getcwd()
        excel_files = [f for f in os.listdir(current_dir) if f.endswith(('.xlsx', '.xls')) and not f.startswith('~$')]
        
        if not excel_files:
            print("\nNo Excel files found in current directory.")
            print("Usage: python final_enhanced_parser.py <excel_file_path>")
        else:
            print(f"\nFound {len(excel_files)} Excel file(s) in current directory:")
            for f in excel_files:
                print(f"  - {f}")
            
            print("\nProcessing all Excel files...\n")
            for excel_file in excel_files:
                file_path = os.path.join(current_dir, excel_file)
                process_excel_file(file_path)
    
    print("\n" + "="*80)
    print("PROCESSING COMPLETE")
    print("="*80)
