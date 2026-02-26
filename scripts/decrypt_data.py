import msoffcrypto
import pandas as pd
import io

# 1. Open the encrypted file
decrypted_buffer = io.BytesIO()
with open('Casenotes 100 Clients_REDACTED.xlsx', 'rb') as f:
    office_file = msoffcrypto.OfficeFile(f)
    office_file.load_key(password='your Password')
    office_file.decrypt(decrypted_buffer)

# 2. Read the decrypted data into Pandas
decrypted_buffer.seek(0)
df = pd.read_excel(decrypted_buffer)
print(df.head())