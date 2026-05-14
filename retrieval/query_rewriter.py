def rewrite_query(original_query: str, conversation_summary: str = "") -> str:
    """Prepend conversation summary to the RAG search query.

    This helps the retriever find contextually relevant articles even when
    the user's latest message is a short follow-up.

    Args:
        original_query: The user's latest message.
        conversation_summary: A summary of the conversation so far.

    Returns:
        The rewritten query string.
    """
    if not conversation_summary or not conversation_summary.strip():
        return original_query

    # Only prepend if the original query is short (likely a follow-up)
    if len(original_query.split()) <= 8:
        return f"Context: {conversation_summary}\n\nQuery: {original_query}"

    return original_query
