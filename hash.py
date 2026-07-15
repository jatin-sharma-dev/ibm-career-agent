import streamlit_authenticator as stauth

# Change "student123" to whatever password you want the user to type in
password_to_hash = "student123"

# This generates the secure bcrypt hash
hashed_password = stauth.Hasher.hash(password_to_hash) 

print("\n--- COPY THE HASH BELOW ---")
print(hashed_password)
print("---------------------------\n")