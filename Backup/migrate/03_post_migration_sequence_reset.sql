-- KanimChat: run ONLY AFTER importing SQLite rows into PostgreSQL.
-- This advances identity sequences to the maximum imported IDs.
-- Do not run this during initial schema creation when data has not been loaded.

SELECT setval(
    pg_get_serial_sequence('public.admins', 'id'),
    COALESCE((SELECT MAX(id) FROM public.admins), 1),
    EXISTS (SELECT 1 FROM public.admins)
);

SELECT setval(
    pg_get_serial_sequence('public.conversations', 'id'),
    COALESCE((SELECT MAX(id) FROM public.conversations), 1),
    EXISTS (SELECT 1 FROM public.conversations)
);

SELECT setval(
    pg_get_serial_sequence('public.messages', 'id'),
    COALESCE((SELECT MAX(id) FROM public.messages), 1),
    EXISTS (SELECT 1 FROM public.messages)
);

SELECT setval(
    pg_get_serial_sequence('public.chat_search_history', 'id'),
    COALESCE((SELECT MAX(id) FROM public.chat_search_history), 1),
    EXISTS (SELECT 1 FROM public.chat_search_history)
);

SELECT setval(
    pg_get_serial_sequence('public.chat_search_history_headings', 'id'),
    COALESCE((SELECT MAX(id) FROM public.chat_search_history_headings), 1),
    EXISTS (SELECT 1 FROM public.chat_search_history_headings)
);

SELECT setval(
    pg_get_serial_sequence('kb.audit_logs', 'audit_id'),
    COALESCE((SELECT MAX(audit_id) FROM kb.audit_logs), 1),
    EXISTS (SELECT 1 FROM kb.audit_logs)
);

SELECT setval(
    pg_get_serial_sequence('kb.knowledge_gap_reviews', 'review_id'),
    COALESCE((SELECT MAX(review_id) FROM kb.knowledge_gap_reviews), 1),
    EXISTS (SELECT 1 FROM kb.knowledge_gap_reviews)
);
