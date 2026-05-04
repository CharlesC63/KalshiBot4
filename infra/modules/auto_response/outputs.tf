output "lambda_arn" {
  value = aws_lambda_function.auto_response.arn
}

output "lambda_role_arn" {
  value = aws_iam_role.auto_response.arn
}

output "history_table_name" {
  value = aws_dynamodb_table.history.name
}
