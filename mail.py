import smtplib
import csv
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv

load_dotenv()

def send_email(to_email, subject, body, sender_email, sender_password):
    """
    Sends an email using an SMTP SSL connection.

    Parameters:
    - to_email (str): Recipient email address.
    - subject (str): Email subject line.
    - body (str): Email content.
    - sender_email (str): Sender email address.
    - sender_password (str): Sender email password (should be stored securely).
    """
    try:
        # Create a multipart email message
        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = to_email
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        # Establish a secure connection to the SMTP server
        server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, to_email, msg.as_string())
        server.quit()

        print(f"Email sent successfully to {to_email}")
    except Exception as e:
        print(f"Failed to send email to {to_email}: {e}")

def main():
    """
    Reads match data from a CSV file and sends personalized emails
    to participants with their match details.
    
    Expects a CSV file with columns: @name, @mail, @match, @matchmail.
    """
    sender_email = os.getenv("email")
    sender_password = os.getenv("passkey")
    csv_file = "matches.csv"  # Path to the CSV file

    # Email subject
    subject = "PROM PACT MATCHES!"

    # Open the CSV file and read each row
    try:
        with open(csv_file, newline='') as file:
            reader = csv.DictReader(file)
            for row in reader:
                name = row['name']
                email = row['mail']
                match = row['match']
                match_email = row['matchmail']

                # Email body with personalized match details
                body = f"""
Hi {name},

Great news! Based on your responses, we believe {match} is the perfect prom date for you.

You can reach them at: {match_email}

I encourage you to reach out, introduce yourself and give it a shot, regardless of any prior experiences with this person. You never know what a fresh start could bring!

Some suggestions:
- Sit next to each other in the mess or CULTURAL NIGHT
- Answer the '36 questions to fall in love' with each other (after all, you've trusted one survey already).
- And most importantly, go with them to PROM.

Also, do tell us how it goes.

Best of luck, and happy connecting!
Warm Regards,
Arjun Maneesh Agarwal
Rushikesh Vishwasrao
"""
                # Send the email
                send_email(email, subject, body, sender_email, sender_password)

    except FileNotFoundError:
        print(f"Error: CSV file '{csv_file}' not found.")
    except KeyError as e:
        print(f"Error: Missing expected column in CSV file: {e}")

if __name__ == "__main__":
    main()
