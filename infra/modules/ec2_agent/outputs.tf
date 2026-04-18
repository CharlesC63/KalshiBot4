output "instance_id" {
  description = "EC2 instance ID."
  value       = aws_instance.this.id
}

output "private_ip" {
  description = "Private IPv4 address of the instance (used for Redis security-group ingress)."
  value       = aws_instance.this.private_ip
}

output "public_ip" {
  description = "Public IPv4 address (if the subnet is public). May be empty for private subnets."
  value       = aws_instance.this.public_ip
}

output "log_stream_name" {
  description = "CloudWatch log stream the CloudWatch agent writes to."
  value       = aws_cloudwatch_log_stream.instance.name
}
