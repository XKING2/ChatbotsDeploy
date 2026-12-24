import getpass
import psycopg


HOST = "aws-1-ap-northeast-2.pooler.supabase.com"
PORT = 5432
DATABASE = "postgres"
USER = "postgres.otpwnsutupuszdonowkf"


def main():
    password = getpass.getpass(
        "Masukkan password database Supabase: "
    )

    try:
        conn = psycopg.connect(
            host=HOST,
            port=PORT,
            dbname=DATABASE,
            user=USER,
            password=password,
            sslmode="require",
            connect_timeout=15,
        )

        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    current_database(),
                    current_user,
                    version()
            """)

            database, user, version = cur.fetchone()

        print("\n================================")
        print("SUPABASE CONNECTION SUCCESS")
        print("================================")
        print("Database :", database)
        print("User     :", user)
        print("Server   :", version.split()[0])
        print("================================")

        conn.close()

    except Exception as error:
        print("\nSUPABASE CONNECTION FAILED")
        print("Error:", type(error).__name__)
        print("Detail:", error)


if __name__ == "__main__":
    main()